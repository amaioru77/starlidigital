/**
 * OpenRouter Service
 * Wrapper for OpenRouter API integration
 * Handles API configuration, query execution, and streaming responses
 */

import type { AgentOptions } from '@/lib/types/agent';
import type { MessageParam } from '@anthropic-ai/sdk/resources';
import { existsSync } from 'fs';

interface OpenRouterMessage {
  role: 'user' | 'assistant' | 'system';
  content: string | Array<{
    type: 'text' | 'image_url';
    text?: string;
    image_url?: { url: string };
  }>;
}

interface OpenRouterStreamChunk {
  id: string;
  choices: Array<{
    delta: {
      content?: string;
      role?: string;
    };
    finish_reason?: string | null;
  }>;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

/**
 * OpenRouter Service
 * Configures and runs queries through OpenRouter API with project-specific settings
 */
export class OpenRouterService {
  private projectPath: string;
  private options: AgentOptions;
  private apiKey: string;
  private baseUrl: string = 'https://openrouter.ai/api/v1';

  constructor(projectPath: string, options: AgentOptions = {}) {
    this.projectPath = projectPath;

    // Get API key from environment
    this.apiKey = process.env.OPENROUTER_API_KEY || '';
    if (!this.apiKey) {
      throw new Error('OPENROUTER_API_KEY environment variable is required');
    }

    this.options = {
      maxTurns: options.maxTurns || parseInt(process.env.AGENT_MAX_TURNS || '25', 10),
      permissionMode: options.permissionMode || 'acceptEdits',
      allowedTools: options.allowedTools || this.getDefaultTools(),
    };

    this.validateProjectPath();
  }

  /**
   * Run an agentic query with OpenRouter API
   * Supports streaming responses and multi-turn conversations
   */
  async *runAgenticQuery(
    message: MessageParam,
    conversationHistory?: MessageParam[]
  ): AsyncGenerator<any> {
    console.log('🤖 Starting OpenRouter API query');
    console.log(`📁 Working directory: ${this.projectPath}`);
    console.log(`⚙️ Max turns: ${this.options.maxTurns}`);

    try {
      // Convert MessageParam to OpenRouter format
      const messages = this.convertToOpenRouterMessages(message, conversationHistory);

      // Get model from environment or use default
      const model = process.env.OPENROUTER_MODEL || 'anthropic/claude-3.5-sonnet';

      console.log(`🤖 Using model: ${model}`);

      // Make streaming request to OpenRouter
      const response = await fetch(`${this.baseUrl}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${this.apiKey}`,
          'HTTP-Referer': process.env.NEXT_PUBLIC_APP_URL || 'http://localhost:3000',
          'X-Title': 'Claude Agent SDK Integration',
        },
        body: JSON.stringify({
          model,
          messages,
          stream: true,
          max_tokens: 4096,
          temperature: 0.7,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`OpenRouter API error: ${response.status} - ${errorText}`);
      }

      // Process streaming response
      yield* this.processStreamingResponse(response);

    } catch (error) {
      console.error('❌ Error in OpenRouter API query:', error);
      throw new Error(
        `OpenRouter API error: ${error instanceof Error ? error.message : 'Unknown error'}`
      );
    }
  }

  /**
   * Process streaming response from OpenRouter
   */
  private async *processStreamingResponse(response: Response): AsyncGenerator<any> {
    const reader = response.body?.getReader();
    if (!reader) {
      throw new Error('No response body available');
    }

    const decoder = new TextDecoder();
    let buffer = '';
    let fullContent = '';
    let tokenUsage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.trim() || line.trim() === 'data: [DONE]') continue;
          if (!line.startsWith('data: ')) continue;

          try {
            const jsonStr = line.slice(6); // Remove 'data: ' prefix
            const chunk: OpenRouterStreamChunk = JSON.parse(jsonStr);

            // Extract content delta
            const delta = chunk.choices[0]?.delta;
            if (delta?.content) {
              fullContent += delta.content;

              // Yield text delta event
              yield {
                type: 'assistant',
                message: {
                  role: 'assistant',
                  content: [
                    {
                      type: 'text',
                      text: delta.content,
                    },
                  ],
                },
              };
            }

            // Capture token usage if available
            if (chunk.usage) {
              tokenUsage = chunk.usage;
            }

            // Check for completion
            if (chunk.choices[0]?.finish_reason) {
              console.log(`✅ Stream completed. Reason: ${chunk.choices[0].finish_reason}`);

              // Yield final result with token usage
              yield {
                type: 'result',
                content: fullContent,
                usage: tokenUsage,
              };
            }
          } catch (parseError) {
            console.warn('Failed to parse streaming chunk:', parseError);
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  /**
   * Convert MessageParam to OpenRouter message format
   */
  private convertToOpenRouterMessages(
    message: MessageParam,
    conversationHistory?: MessageParam[]
  ): OpenRouterMessage[] {
    const messages: OpenRouterMessage[] = [];

    // Add conversation history if provided
    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        messages.push(this.convertSingleMessage(msg));
      }
    }

    // Add current message
    messages.push(this.convertSingleMessage(message));

    return messages;
  }

  /**
   * Convert a single MessageParam to OpenRouter format
   */
  private convertSingleMessage(message: MessageParam): OpenRouterMessage {
    const role = message.role as 'user' | 'assistant' | 'system';

    // Handle string content
    if (typeof message.content === 'string') {
      return {
        role,
        content: message.content,
      };
    }

    // Handle array of content blocks
    if (Array.isArray(message.content)) {
      const contentBlocks: Array<{
        type: 'text' | 'image_url';
        text?: string;
        image_url?: { url: string };
      }> = [];

      for (const block of message.content) {
        if (block.type === 'text' && 'text' in block) {
          contentBlocks.push({
            type: 'text',
            text: block.text,
          });
        } else if (block.type === 'image' && 'source' in block) {
          // Convert image source to OpenRouter format
          const source = block.source as any;
          if (source.type === 'url') {
            contentBlocks.push({
              type: 'image_url',
              image_url: { url: source.url },
            });
          } else if (source.type === 'base64') {
            // Convert base64 to data URL
            contentBlocks.push({
              type: 'image_url',
              image_url: { url: `data:${source.media_type};base64,${source.data}` },
            });
          }
        } else if (block.type === 'document' && 'source' in block) {
          // For documents, add a text note (OpenRouter doesn't directly support documents like Claude)
          const source = block.source as any;
          contentBlocks.push({
            type: 'text',
            text: `[Document attached: ${source.url || 'PDF document'}]`,
          });
        }
      }

      return {
        role,
        content: contentBlocks,
      };
    }

    // Fallback
    return {
      role,
      content: '',
    };
  }

  /**
   * Get default tools available
   * Note: OpenRouter doesn't have the same tool system as Claude Agent SDK
   * This is kept for compatibility but tools would need to be implemented differently
   */
  private getDefaultTools(): string[] {
    return [
      'Task',
      'Bash',
      'Glob',
      'Grep',
      'LS',
      'Read',
      'Edit',
      'MultiEdit',
      'Write',
      'WebFetch',
      'WebSearch',
    ];
  }

  /**
   * Validate project path exists
   */
  private validateProjectPath(): void {
    if (!existsSync(this.projectPath)) {
      throw new Error(`Project directory does not exist: ${this.projectPath}`);
    }

    console.log(`✅ Project directory validated: ${this.projectPath}`);
  }
}