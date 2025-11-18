/**
 * Unified AI Service Factory
 * Creates the appropriate AI service based on environment configuration
 * Supports: OpenRouter (any model), Gemini 2.5 Pro, Claude (via OpenRouter)
 */

import type { AgentOptions } from '@/lib/types/agent';
import { OpenRouterService } from './openrouter-service';
import { GeminiService } from './gemini-service';

export type AIProvider = 'openrouter' | 'gemini';

export interface AIServiceConfig {
  provider?: AIProvider;
  projectPath: string;
  options?: AgentOptions;
}

/**
 * Factory function to create the appropriate AI service
 */
export function createAIService(config: AIServiceConfig) {
  // Determine provider from environment or config
  const provider = config.provider || getProviderFromEnv();

  console.log(`🤖 Creating AI service: ${provider}`);

  switch (provider) {
    case 'gemini':
      return new GeminiService(config.projectPath, config.options);

    case 'openrouter':
      return new OpenRouterService(config.projectPath, config.options);

    default:
      throw new Error(
        `Unknown AI provider: ${provider}. Supported: openrouter, gemini`
      );
  }
}

/**
 * Determine which provider to use based on environment variables
 */
function getProviderFromEnv(): AIProvider {
  // Check explicit provider setting
  const explicitProvider = process.env.AI_PROVIDER?.toLowerCase();
  if (explicitProvider === 'gemini' || explicitProvider === 'openrouter') {
    return explicitProvider as AIProvider;
  }

  // Auto-detect based on which API key is present
  if (process.env.GEMINI_API_KEY) {
    return 'gemini';
  }

  if (process.env.OPENROUTER_API_KEY) {
    return 'openrouter';
  }

  // Default to OpenRouter if no keys are set (will throw error later)
  return 'openrouter';
}

/**
 * Get the current provider name for logging/display
 */
export function getCurrentProvider(): string {
  const provider = getProviderFromEnv();

  switch (provider) {
    case 'gemini':
      return `Google Gemini (${process.env.GEMINI_MODEL || 'gemini-2.0-flash-exp'})`;
    case 'openrouter':
      return `OpenRouter (${process.env.OPENROUTER_MODEL || 'anthropic/claude-3.5-sonnet'})`;
    default:
      return 'Unknown Provider';
  }
}

/**
 * Check if the current provider is properly configured
 */
export function isProviderConfigured(): { configured: boolean; error?: string } {
  const provider = getProviderFromEnv();

  switch (provider) {
    case 'gemini':
      if (!process.env.GEMINI_API_KEY) {
        return {
          configured: false,
          error: 'GEMINI_API_KEY environment variable is required',
        };
      }
      return { configured: true };

    case 'openrouter':
      if (!process.env.OPENROUTER_API_KEY) {
        return {
          configured: false,
          error: 'OPENROUTER_API_KEY environment variable is required',
        };
      }
      return { configured: true };

    default:
      return {
        configured: false,
        error: 'No AI provider configured. Set GEMINI_API_KEY or OPENROUTER_API_KEY',
      };
  }
}