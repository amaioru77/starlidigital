/**
 * Agent Module Exports (OpenRouter Version)
 * Public interface for the OpenRouter API integration
 */

export { Agent } from './agent';
export { OpenRouterService } from './openrouter-service';
export { EventProcessor } from './event-processor';
export { buildMessageParam } from './message-builder';
export { countTokens } from './token-counter';

// Re-export types from the Agent SDK for compatibility
export type { MessageParam } from '@anthropic-ai/sdk/resources';