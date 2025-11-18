/**
 * Gemini Service with Built-in Tool Integration
 * Wrapper for Google Gemini API with direct file system and shell tool support
 * Handles API configuration, query execution, streaming, and file operations
 */

import type { AgentOptions } from '@/lib/types/agent';
import type { MessageParam } from '@anthropic-ai/sdk/resources';
import { existsSync, readFileSync, writeFileSync, readdirSync, statSync } from 'fs';
import { exec } from 'child_process';
import { promisify } from 'util';
import { join, resolve, relative } from 'path';
import { glob } from 'glob';

const execAsync = promisify(exec);

interface GeminiMessage {
  role: 'user' | 'model';
  parts: Array<{
    text?: string;
    inlineData?: {
      mimeType: string;
      data: string;
    };
    fileData?: {
      mimeType: string;
      fileUri: string;
    };
  }>;
}

interface GeminiStreamChunk {
  candidates?: Array<{
    content: {
      parts: Array<{
        text?: string;
      }>;
      role: string;
    };
    finishReason?: string;
  }>;
  usageMetadata?: {
    promptTokenCount: number;
    candidatesTokenCount: number;
    totalTokenCount: number;
  };
}

interface ToolResult {
  success: boolean;
  output: string;
  error?: string;
}

/**
 * Gemini Service
 * Configures and runs queries through Google Gemini API with built-in tool integration
 */
export class GeminiService {
  private projectPath: string;
  private options: AgentOptions;
  private apiKey: string;
  private baseUrl: string = 'https://generativelanguage.googleapis.com/v1beta';
  private model: string;
  private maxRetries: number = 3;
  private retryDelay: number = 1000;

  constructor(projectPath: string, options: AgentOptions = {}) {
    this.projectPath = resolve(projectPath);

    this.apiKey = process.env.GEMINI_API_KEY || '';
    if (!this.apiKey) {
      throw new Error('GEMINI_API_KEY environment variable is required');
    }

    this.model = process.env.GEMINI_MODEL || 'gemini-2.0-flash-exp';

    this.options = {
      maxTurns: options.maxTurns || parseInt(process.env.AGENT_MAX_TURNS || '25', 10),
      permissionMode: options.permissionMode || 'acceptEdits',
      allowedTools: options.allowedTools || this.getDefaultTools(),
    };

    this.validateProjectPath();
  }

  /**
   * Generate initial instructions for Gemini AI about built-in tool usage
   */
  private getInitialToolInstructions(): MessageParam {
    return {
      role: 'assistant',
      content: `You are Gemini AI with direct access to file system and shell tools.
All operations execute relative to the project directory: ${this.projectPath}

Available tools:
- Bash: Execute shell commands safely. Input: { "command": "shell command" }
- LS: List directory contents. Input: { "path": "directory/path" } (defaults to ".")
- Glob: Find files by pattern. Input: { "pattern": "**/*.js" }
- Grep: Search file contents. Input: { "pattern": "search term", "path": "." }
- Read: Read file contents. Input: { "path": "file/path.txt" }
- Write: Write/create files. Input: { "path": "file/path.txt", "content": "file content" }
- Edit: Edit files with search/replace. Input: { "path": "file.txt", "old_str": "find", "new_str": "replace" }
- MultiEdit: Edit multiple files. Input: { "edits": [{"path": "...", "old_str": "...", "new_str": "..."}] }
- Task: Plan tasks. Input: { "task": "task description" }

CRITICAL: Respond with JSON in this EXACT format:

{
  "type": "tool_use",
  "id": "unique_id_here",
  "name": "ToolName",
  "input": {
    "param": "value"
  }
}

Guidelines:
1. Use plain JSON, no markdown code blocks
2. Unique ID for each tool call (e.g., "write_001", "read_002")
3. Use \\n for newlines in multi-line content
4. Wait for tool results before continuing
5. All file paths are relative to project directory

Example Write:
{
  "type": "tool_use",
  "id": "write_001",
  "name": "Write",
  "input": {
    "path": "src/hello.js",
    "content": "console.log('Hello');\\n"
  }
}

Example Edit:
{
  "type": "tool_use",
  "id": "edit_001",
  "name": "Edit",
  "input": {
    "path": "src/config.js",
    "old_str": "port: 3000",
    "new_str": "port: 8080"
  }
}`
    };
  }

  /**
   * Run an agentic query with Gemini API and built-in tools
   */
  async *runAgenticQuery(
    message: MessageParam,
    conversationHistory?: MessageParam[]
  ): AsyncGenerator<any> {
    console.log('🤖 Starting Gemini API query with built-in tools');
    console.log(`📁 Working directory: ${this.projectPath}`);
    console.log(`⚙️ Max turns: ${this.options.maxTurns}`);
    console.log(`🤖 Using model: ${this.model}`);

    try {
      let currentHistory = conversationHistory || [];
      let turnsRemaining = this.options.maxTurns;

      if (!conversationHistory || conversationHistory.length === 0) {
        currentHistory.push(this.getInitialToolInstructions());
      }

      while (turnsRemaining > 0) {
        const contents = this.convertToGeminiMessages(message, currentHistory);
        const url = `${this.baseUrl}/models/${this.model}:streamGenerateContent?key=${this.apiKey}&alt=sse`;

        const requestBody = {
          contents,
          generationConfig: {
            temperature: 0.7,
            topK: 40,
            topP: 0.95,
            maxOutputTokens: 8192,
          },
          safetySettings: [
            {
              category: 'HARM_CATEGORY_HARASSMENT',
              threshold: 'BLOCK_MEDIUM_AND_ABOVE',
            },
            {
              category: 'HARM_CATEGORY_HATE_SPEECH',
              threshold: 'BLOCK_MEDIUM_AND_ABOVE',
            },
            {
              category: 'HARM_CATEGORY_SEXUALLY_EXPLICIT',
              threshold: 'BLOCK_MEDIUM_AND_ABOVE',
            },
            {
              category: 'HARM_CATEGORY_DANGEROUS_CONTENT',
              threshold: 'BLOCK_MEDIUM_AND_ABOVE',
            },
          ],
        };

        console.log(`📤 Sending request to Gemini API (Turn ${this.options.maxTurns - turnsRemaining + 1})`);

        const response = await this.makeRequestWithRetry(url, requestBody);

        let assistantResponse = '';
        let hasToolCalls = false;
        const toolRequests: Array<{ name: string; input: any; id: string }> = [];

        for await (const chunk of this.processStreamingResponse(response)) {
          yield chunk;

          if (chunk.type === 'assistant' && chunk.message?.content?.[0]?.text) {
            assistantResponse += chunk.message.content[0].text;
          }

          if (chunk.type === 'result') {
            assistantResponse = chunk.content || assistantResponse;
          }

          const chunkToolRequests = this.extractToolRequests(chunk);
          if (chunkToolRequests.length > 0) {
            console.log(`📋 Found ${chunkToolRequests.length} tool request(s) in chunk`);
            toolRequests.push(...chunkToolRequests);
            hasToolCalls = true;
          }
        }

        console.log(`📝 Full assistant response:\n${assistantResponse.substring(0, 500)}...`);

        if (toolRequests.length === 0 && assistantResponse.trim()) {
          console.log('🔍 Checking full response for tool requests...');
          const textToolRequests = this.extractToolRequestsFromText(assistantResponse);
          if (textToolRequests.length > 0) {
            console.log(`📋 Found ${textToolRequests.length} tool request(s) in full response`);
            toolRequests.push(...textToolRequests);
            hasToolCalls = true;
          }
        }

        console.log(`🔧 Total tool requests found: ${toolRequests.length}`);

        if (toolRequests.length > 0) {
          console.log(`🔧 Executing ${toolRequests.length} tool requests`);

          for (const toolRequest of toolRequests) {
            const toolResult = await this.executeTool(toolRequest);

            yield {
              type: 'tool_start',
              tool_name: toolRequest.name,
              tool_input: toolRequest.input,
              tool_id: toolRequest.id,
            };

            yield {
              type: 'tool_stop',
              tool_id: toolRequest.id,
              tool_result: toolResult.output,
              is_error: !toolResult.success,
            };

            assistantResponse += `\n\n[Tool Result: ${toolRequest.name}]\n${toolResult.output}`;
          }
        }

        currentHistory.push(message);
        currentHistory.push({
          role: 'assistant',
          content: assistantResponse,
        });

        if (!hasToolCalls) {
          break;
        }

        message = {
          role: 'user',
          content: 'Continue with the next step based on the tool results.',
        };

        turnsRemaining--;
      }

      console.log(`✅ Completed Gemini query (${this.options.maxTurns - turnsRemaining} turns)`);
    } catch (error) {
      console.error('❌ Error in Gemini API query:', error);
      throw new Error(
        `Gemini API error: ${error instanceof Error ? error.message : 'Unknown error'}`
      );
    }
  }

  /**
   * Execute a built-in tool
   */
  private async executeTool(tool: { name: string; input: any; id: string }): Promise<ToolResult> {
    console.log(`🔧 Executing tool: ${tool.name}`);
    console.log(`📥 Input:`, JSON.stringify(tool.input, null, 2));

    try {
      let result: string;

      switch (tool.name.toLowerCase()) {
        case 'bash':
          result = await this.toolBash(tool.input);
          break;
        case 'ls':
          result = await this.toolLS(tool.input);
          break;
        case 'glob':
          result = await this.toolGlob(tool.input);
          break;
        case 'grep':
          result = await this.toolGrep(tool.input);
          break;
        case 'read':
          result = await this.toolRead(tool.input);
          break;
        case 'write':
          result = await this.toolWrite(tool.input);
          break;
        case 'edit':
          result = await this.toolEdit(tool.input);
          break;
        case 'multiedit':
          result = await this.toolMultiEdit(tool.input);
          break;
        case 'task':
          result = await this.toolTask(tool.input);
          break;
        default:
          throw new Error(`Unknown tool: ${tool.name}`);
      }

      console.log(`✅ Tool ${tool.name} succeeded`);
      return {
        success: true,
        output: result,
      };
    } catch (error) {
      console.error(`❌ Tool ${tool.name} error:`, error);
      return {
        success: false,
        output: '',
        error: error instanceof Error ? error.message : 'Unknown error',
      };
    }
  }

  /**
   * Tool: Execute shell command
   */
  private async toolBash(input: { command: string }): Promise<string> {
    const { command } = input;
    console.log(`🐚 Executing: ${command}`);

    try {
      const { stdout, stderr } = await execAsync(command, {
        cwd: this.projectPath,
        timeout: 30000,
        maxBuffer: 10 * 1024 * 1024, // 10MB
      });

      return stdout + (stderr ? `\n[stderr]\n${stderr}` : '');
    } catch (error: any) {
      throw new Error(`Command failed: ${error.message}\n${error.stdout || ''}\n${error.stderr || ''}`);
    }
  }

  /**
   * Tool: List directory contents
   */
  private async toolLS(input: { path?: string }): Promise<string> {
    const targetPath = resolve(this.projectPath, input.path || '.');

    if (!existsSync(targetPath)) {
      throw new Error(`Path does not exist: ${input.path || '.'}`);
    }

    const items = readdirSync(targetPath);
    const details = items.map(item => {
      const itemPath = join(targetPath, item);
      const stats = statSync(itemPath);
      const type = stats.isDirectory() ? 'DIR' : 'FILE';
      const size = stats.isDirectory() ? '' : `${stats.size}B`;
      return `${type.padEnd(5)} ${item.padEnd(40)} ${size}`;
    });

    return details.join('\n');
  }

  /**
   * Tool: Find files by glob pattern
   */
  private async toolGlob(input: { pattern: string }): Promise<string> {
    const files = await glob(input.pattern, {
      cwd: this.projectPath,
      ignore: ['node_modules/**', '.git/**', 'dist/**', 'build/**'],
    });

    return files.length > 0 ? files.join('\n') : 'No files found';
  }

  /**
   * Tool: Search file contents
   */
  private async toolGrep(input: { pattern: string; path?: string }): Promise<string> {
    const searchPath = resolve(this.projectPath, input.path || '.');
    const pattern = new RegExp(input.pattern, 'i');

    const results: string[] = [];
    const files = await glob('**/*', {
      cwd: searchPath,
      ignore: ['node_modules/**', '.git/**', 'dist/**', 'build/**'],
      nodir: true,
    });

    for (const file of files) {
      const filePath = join(searchPath, file);
      try {
        const content = readFileSync(filePath, 'utf-8');
        const lines = content.split('\n');

        lines.forEach((line, index) => {
          if (pattern.test(line)) {
            results.push(`${file}:${index + 1}: ${line.trim()}`);
          }
        });
      } catch (error) {
        // Skip binary or unreadable files
      }
    }

    return results.length > 0 ? results.join('\n') : 'No matches found';
  }

  /**
   * Tool: Read file contents
   */
  private async toolRead(input: { path: string }): Promise<string> {
    const filePath = resolve(this.projectPath, input.path);

    if (!existsSync(filePath)) {
      throw new Error(`File does not exist: ${input.path}`);
    }

    const content = readFileSync(filePath, 'utf-8');
    return content;
  }

  /**
   * Tool: Write file contents
   */
  private async toolWrite(input: { path: string; content: string }): Promise<string> {
    const filePath = resolve(this.projectPath, input.path);

    writeFileSync(filePath, input.content, 'utf-8');
    return `File written successfully: ${input.path}`;
  }

  /**
   * Tool: Edit file with search and replace
   */
  private async toolEdit(input: { path: string; old_str: string; new_str: string }): Promise<string> {
    const filePath = resolve(this.projectPath, input.path);

    if (!existsSync(filePath)) {
      throw new Error(`File does not exist: ${input.path}`);
    }

    let content = readFileSync(filePath, 'utf-8');

    if (!content.includes(input.old_str)) {
      throw new Error(`String not found in file: ${input.old_str}`);
    }

    content = content.replace(input.old_str, input.new_str);
    writeFileSync(filePath, content, 'utf-8');

    return `File edited successfully: ${input.path}`;
  }

  /**
   * Tool: Edit multiple files
   */
  private async toolMultiEdit(input: { edits: Array<{ path: string; old_str: string; new_str: string }> }): Promise<string> {
    const results: string[] = [];

    for (const edit of input.edits) {
      try {
        const result = await this.toolEdit(edit);
        results.push(result);
      } catch (error) {
        results.push(`Error editing ${edit.path}: ${error instanceof Error ? error.message : 'Unknown error'}`);
      }
    }

    return results.join('\n');
  }

  /**
   * Tool: Task planning
   */
  private async toolTask(input: { task: string }): Promise<string> {
    return `Task acknowledged: ${input.task}\n\nPlease break this down into specific actions using the available tools.`;
  }

  /**
   * Make API request with retry logic
   */
  private async makeRequestWithRetry(url: string, requestBody: any): Promise<Response> {
    let lastError: Error | null = null;

    for (let attempt = 0; attempt < this.maxRetries; attempt++) {
      try {
        const response = await fetch(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(requestBody),
        });

        if (response.status === 503 || response.status === 429 || response.status === 500) {
          const errorText = await response.text();
          const delay = this.retryDelay * Math.pow(2, attempt);

          console.warn(`⚠️  Gemini API error ${response.status} (attempt ${attempt + 1}/${this.maxRetries})`);
          console.warn(`   ${errorText.substring(0, 200)}`);

          if (attempt < this.maxRetries - 1) {
            console.log(`   Retrying in ${delay}ms...`);
            await this.sleep(delay);
            continue;
          } else {
            throw new Error(`Gemini API error after ${this.maxRetries} attempts: ${response.status} - ${errorText}`);
          }
        }

        if (!response.ok) {
          const errorText = await response.text();
          throw new Error(`Gemini API error: ${response.status} - ${errorText}`);
        }

        if (attempt > 0) {
          console.log(`✅ Request succeeded after ${attempt + 1} attempt(s)`);
        }
        return response;

      } catch (error) {
        lastError = error instanceof Error ? error : new Error('Unknown error');

        if (error instanceof TypeError || (error as any).code === 'ECONNRESET') {
          const delay = this.retryDelay * Math.pow(2, attempt);
          console.warn(`⚠️  Network error (attempt ${attempt + 1}/${this.maxRetries}): ${lastError.message}`);

          if (attempt < this.maxRetries - 1) {
            console.log(`   Retrying in ${delay}ms...`);
            await this.sleep(delay);
            continue;
          }
        }

        throw lastError;
      }
    }

    throw lastError || new Error('Request failed after all retries');
  }

  private sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  private extractToolRequests(message: any): Array<{ name: string; input: any; id: string }> {
    const requests: Array<{ name: string; input: any; id: string }> = [];

    if (message?.candidates) {
      for (const candidate of message.candidates) {
        const parts = candidate?.content?.parts || [];
        for (const part of parts) {
          if (part.toolCall) {
            requests.push({
              name: part.toolCall.name,
              input: part.toolCall.args,
              id: part.toolCall.id,
            });
          }
        }
      }
    }

    if (requests.length === 0 && message?.candidates) {
      for (const candidate of message.candidates) {
        const parts = candidate?.content?.parts || [];
        for (const part of parts) {
          if (part.text) {
            const textToolRequests = this.extractToolRequestsFromText(part.text);
            requests.push(...textToolRequests);
          }
        }
      }
    }

    return requests;
  }

  private extractToolRequestsFromText(text: string): Array<{ name: string; input: any; id: string }> {
    const requests: Array<{ name: string; input: any; id: string }> = [];

    const jsonPatterns = [
      /\{[^{}]*"type"\s*:\s*"tool_use"[^{}]*\}/g,
      /\{[\s\S]*?"type"\s*:\s*"tool_use"[\s\S]*?\n\}/gm,
    ];

    for (const pattern of jsonPatterns) {
      let match;
      pattern.lastIndex = 0;

      while ((match = pattern.exec(text)) !== null) {
        const jsonStr = match[0];

        try {
          let parsed = this.parseToolUseJson(jsonStr);

          if (parsed && parsed.type === 'tool_use' && parsed.name && parsed.id) {
            requests.push({
              name: parsed.name,
              input: parsed.input || {},
              id: parsed.id,
            });
            console.log(`✅ Extracted tool request from text: ${parsed.name} (id: ${parsed.id})`);
          }
        } catch (error) {
          console.warn('Failed to parse potential tool request:', jsonStr.substring(0, 100));
        }
      }

      if (requests.length > 0) break;
    }

    if (requests.length === 0) {
      try {
        const trimmed = text.trim();
        if (trimmed.startsWith('{') && trimmed.includes('"tool_use"')) {
          const parsed = this.parseToolUseJson(trimmed);
          if (parsed && parsed.type === 'tool_use' && parsed.name && parsed.id) {
            requests.push({
              name: parsed.name,
              input: parsed.input || {},
              id: parsed.id,
            });
            console.log(`✅ Extracted tool request from full text: ${parsed.name}`);
          }
        }
      } catch (error) {
        // Ignore
      }
    }

    return requests;
  }

  private parseToolUseJson(jsonStr: string): any {
    try {
      return JSON.parse(jsonStr);
    } catch {
      let braceCount = 0;
      let startIndex = jsonStr.indexOf('{');

      if (startIndex === -1) return null;

      for (let i = startIndex; i < jsonStr.length; i++) {
        if (jsonStr[i] === '{') braceCount++;
        if (jsonStr[i] === '}') braceCount--;

        if (braceCount === 0) {
          const extractedJson = jsonStr.substring(startIndex, i + 1);
          try {
            return JSON.parse(extractedJson);
          } catch {
            return null;
          }
        }
      }
    }

    return null;
  }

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
          if (!line.trim() || !line.startsWith('data: ')) continue;

          try {
            const jsonStr = line.slice(6);
            const chunk: GeminiStreamChunk = JSON.parse(jsonStr);

            const candidate = chunk.candidates?.[0];
            if (candidate?.content?.parts) {
              for (const part of candidate.content.parts) {
                if (part.text) {
                  fullContent += part.text;

                  yield {
                    type: 'assistant',
                    message: {
                      role: 'assistant',
                      content: [
                        {
                          type: 'text',
                          text: part.text,
                        },
                      ],
                    },
                  };
                }
              }
            }

            if (chunk.usageMetadata) {
              tokenUsage = {
                prompt_tokens: chunk.usageMetadata.promptTokenCount,
                completion_tokens: chunk.usageMetadata.candidatesTokenCount,
                total_tokens: chunk.usageMetadata.totalTokenCount,
              };
            }

            if (candidate?.finishReason) {
              console.log(`✅ Stream completed. Reason: ${candidate.finishReason}`);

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

  private convertToGeminiMessages(
    message: MessageParam,
    conversationHistory?: MessageParam[]
  ): GeminiMessage[] {
    const messages: GeminiMessage[] = [];

    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        messages.push(this.convertSingleMessage(msg));
      }
    }

    messages.push(this.convertSingleMessage(message));

    return messages;
  }

  private convertSingleMessage(message: MessageParam): GeminiMessage {
    const role = message.role === 'assistant' ? 'model' : 'user';

    const parts: Array<{
      text?: string;
      inlineData?: {
        mimeType: string;
        data: string;
      };
      fileData?: {
        mimeType: string;
        fileUri: string;
      };
    }> = [];

    if (typeof message.content === 'string') {
      parts.push({ text: message.content });
      return { role, parts };
    }

    if (Array.isArray(message.content)) {
      for (const block of message.content) {
        if (block.type === 'text' && 'text' in block) {
          parts.push({ text: block.text });
        } else if (block.type === 'image' && 'source' in block) {
          const source = block.source as any;

          if (source.type === 'url') {
            parts.push({
              text: `[Image URL: ${source.url}]`,
            });
          } else if (source.type === 'base64') {
            parts.push({
              inlineData: {
                mimeType: source.media_type || 'image/jpeg',
                data: source.data,
              },
            });
          }
        } else if (block.type === 'document' && 'source' in block) {
          const source = block.source as any;

          if (source.type === 'url') {
            parts.push({
              text: `[Document URL: ${source.url}]`,
            });
          } else if (source.type === 'base64') {
            parts.push({
              inlineData: {
                mimeType: source.media_type || 'application/pdf',
                data: source.data,
              },
            });
          }
        }
      }
    }

    if (parts.length === 0) {
      parts.push({ text: '' });
    }

    return { role, parts };
  }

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
    ];
  }

  private validateProjectPath(): void {
    if (!existsSync(this.projectPath)) {
      throw new Error(`Project directory does not exist: ${this.projectPath}`);
    }

    console.log(`✅ Project directory validated: ${this.projectPath}`);
  }
}