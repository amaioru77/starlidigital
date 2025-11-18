/**
 * Unified Agent
 * Main orchestrator that works with both OpenRouter and Gemini
 * Automatically selects the right service based on environment configuration
 */

import { db } from '@/lib/db/drizzle';
import { chatMessages } from '@/lib/db/schema';
import { GitOperations } from '@/lib/github/git-operations';
import { sessionManager } from '@/lib/sessions';
import type { AgentConfig, StreamEvent } from '@/lib/types/agent';
import type { MessageParam } from '@anthropic-ai/sdk/resources';
import { eq } from 'drizzle-orm';
import { createAIService, getCurrentProvider, isProviderConfigured } from './ai-service-factory';
import { EventProcessor } from './event-processor';

/**
 * Unified Agent
 * Orchestrates AI services with session isolation and GitHub integration
 */
export class Agent {
  private projectId: string;
  private sessionId: string;
  private assistantMessageId: string;
  private userId: string;
  private githubToken: string | null;

  private sessionPath: string;
  private aiService: any; // Can be OpenRouterService or GeminiService
  private eventProcessor: EventProcessor;
  private gitOperations: GitOperations | null;
  private conversationHistory: MessageParam[] = [];

  constructor(config: AgentConfig) {
    this.projectId = config.projectId;
    this.sessionId = config.sessionId;
    this.assistantMessageId = config.assistantMessageId;
    this.userId = config.userId;
    this.githubToken = config.githubToken;

    // Get session-specific working directory
    this.sessionPath = sessionManager.getSessionPath(this.projectId, this.sessionId);

    // Check if provider is configured
    const providerCheck = isProviderConfigured();
    if (!providerCheck.configured) {
      throw new Error(providerCheck.error);
    }

    // Initialize AI service (auto-detects provider)
    this.aiService = createAIService({
      projectPath: this.sessionPath,
      options: config.options,
    });

    this.eventProcessor = new EventProcessor();
    this.gitOperations = this.githubToken ? new GitOperations() : null;

    console.log(`🚀 Agent initialized for project ${this.projectId}, session ${this.sessionId}`);
    console.log(`📁 Working directory: ${this.sessionPath}`);
    console.log(`🤖 Using provider: ${getCurrentProvider()}`);
  }

  /**
   * Run the agent and stream responses
   */
  async *run(message: MessageParam, remoteId?: string | null): AsyncGenerator<StreamEvent> {
    console.log(`🤖 Processing request for project ${this.projectId}, session ${this.sessionId}`);

    const startTime = Date.now();

    try {
      // Add user message to conversation history
      this.conversationHistory.push(message);

      // Stream events from AI service
      const apiMessages = this.aiService.runAgenticQuery(
        message,
        this.conversationHistory.slice(0, -1) // Pass history excluding current message
      );

      let assistantResponse = '';
      let tokenUsage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };

      for await (const apiMessage of apiMessages) {
        if (apiMessage.type === 'assistant') {
          // Process assistant message and yield client events
          const clientEvents = this.eventProcessor.processMessage(apiMessage);

          for await (const event of clientEvents) {
            yield event;
          }

          // Accumulate response
          if (apiMessage.message?.content?.[0]?.text) {
            assistantResponse += apiMessage.message.content[0].text;
          }
        } else if (apiMessage.type === 'result') {
          // Capture token usage from final result
          if (apiMessage.usage) {
            tokenUsage = apiMessage.usage;
          }
        }
      }

      // Add assistant response to conversation history
      if (assistantResponse) {
        this.conversationHistory.push({
          role: 'assistant',
          content: assistantResponse,
        });
      }

      // Finalize processing
      await this.finalizeProcessing(tokenUsage);

      // Send completion event
      yield {
        type: 'message_complete',
        remoteId: remoteId || null,
      };

      const duration = Date.now() - startTime;
      console.log(`⏱️ Total processing time: ${(duration / 1000).toFixed(2)}s`);
    } catch (error) {
      console.error(`❌ Error in agent workflow:`, error);
      await this.handleError(error);
      yield {
        type: 'error',
        message: error instanceof Error ? error.message : 'Unknown error occurred',
      };
    }
  }

  /**
   * Finalize processing: commit changes and update database
   */
  private async finalizeProcessing(tokenUsage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  }): Promise<void> {
    try {
      // Get accumulated data from event processor
      const blocks = this.eventProcessor.getAccumulatedBlocks();
      const content = this.eventProcessor.getAccumulatedContent();

      console.log(`📊 Token usage: ${tokenUsage.total_tokens} total`);

      // Commit changes to GitHub if token is available
      let commitSha: string | null = null;
      if (this.gitOperations && this.githubToken) {
        try {
          const commit = await this.commitSessionChanges();
          commitSha = commit?.sha || null;

          if (commitSha) {
            console.log(`✅ Committed changes: ${commitSha.substring(0, 8)}`);
          } else {
            console.log(`ℹ️ No changes to commit`);
          }
        } catch (error) {
          console.error(`⚠️ Failed to commit changes (non-fatal):`, error);
          // Continue without commit
        }
      } else {
        console.log(`ℹ️ Skipping GitHub commit: no token available`);
      }

      // Update assistant message in database
      await this.updateAssistantMessage({
        content,
        blocks,
        tokenUsage: {
          inputTokens: tokenUsage.prompt_tokens,
          outputTokens: tokenUsage.completion_tokens,
          contextTokens: 0,
          totalTokens: tokenUsage.total_tokens,
        },
        commitSha,
      });

      console.log(`✅ Successfully finalized processing`);
    } catch (error) {
      console.error(`❌ Error finalizing processing:`, error);
      throw error;
    }
  }

  /**
   * Commit session changes to GitHub
   */
  private async commitSessionChanges() {
    if (!this.gitOperations || !this.githubToken) {
      return null;
    }

    try {
      const commit = await this.gitOperations.commitSessionChanges({
        sessionPath: this.sessionPath,
        sessionId: this.sessionId,
        message: undefined, // Let it generate automatically
        githubToken: this.githubToken,
        userId: this.userId,
      });

      return commit;
    } catch (error) {
      console.error(`❌ Error committing session changes:`, error);
      throw error;
    }
  }

  /**
   * Update assistant message in database
   */
  private async updateAssistantMessage(data: {
    content: string;
    blocks: unknown[];
    tokenUsage: {
      inputTokens: number;
      outputTokens: number;
      contextTokens: number;
      totalTokens: number;
    };
    commitSha: string | null;
  }): Promise<void> {
    try {
      await db
        .update(chatMessages)
        .set({
          content: data.content || null,
          blocks: data.blocks as Record<string, unknown>[],
          tokensInput: data.tokenUsage.inputTokens,
          tokensOutput: data.tokenUsage.outputTokens,
          contextTokens: data.tokenUsage.contextTokens,
          commitSha: data.commitSha,
        })
        .where(eq(chatMessages.id, this.assistantMessageId));

      console.log(`✅ Updated assistant message ${this.assistantMessageId} in database`);
    } catch (error) {
      console.error(`❌ Error updating assistant message:`, error);
      throw error;
    }
  }

  /**
   * Handle errors during agent execution
   */
  private async handleError(error: unknown): Promise<void> {
    try {
      const errorMessage = error instanceof Error ? error.message : 'Unknown error occurred';

      // Get whatever content was accumulated before the error
      const partialBlocks = this.eventProcessor.getAccumulatedBlocks();
      const partialContent = this.eventProcessor.getAccumulatedContent();
      const tokenUsage = this.eventProcessor.getTokenUsage();

      // Add error block
      const errorBlocks = [
        ...partialBlocks,
        {
          type: 'error',
          message: errorMessage,
        },
      ];

      const errorContent = partialContent
        ? `${partialContent}\n\n**Error:** ${errorMessage}`
        : `**Error:** ${errorMessage}`;

      // Update database with error state
      await db
        .update(chatMessages)
        .set({
          content: errorContent,
          blocks: errorBlocks as Record<string, unknown>[],
          tokensInput: tokenUsage.inputTokens,
          tokensOutput: tokenUsage.outputTokens,
          contextTokens: tokenUsage.contextTokens,
        })
        .where(eq(chatMessages.id, this.assistantMessageId));

      console.log(`✅ Updated assistant message with error state`);
    } catch (dbError) {
      console.error(`❌ Failed to update database with error state:`, dbError);
    }
  }

  /**
   * Clear conversation history (useful for starting fresh conversations)
   */
  clearHistory(): void {
    this.conversationHistory = [];
  }

  /**
   * Get current conversation history
   */
  getHistory(): MessageParam[] {
    return [...this.conversationHistory];
  }

  /**
   * Get information about the current AI provider
   */
  getProviderInfo(): string {
    return getCurrentProvider();
  }
}