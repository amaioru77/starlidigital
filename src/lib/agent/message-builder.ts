/**
 * Message Builder
 * Constructs AI-compatible MessageParam structures from various inputs
 * Works with OpenRouter (any model) and Gemini APIs
 * Used to format messages for the AI services
 */

import type { UploadResult } from '@/lib/storage';
import type {
  DocumentBlockParam,
  ImageBlockParam,
  MessageParam,
  TextBlockParam,
  URLPDFSource,
} from '@anthropic-ai/sdk/resources';

// Supported image MIME types for AI APIs
type SupportedImageMediaType = 'image/jpeg' | 'image/png' | 'image/gif' | 'image/webp';

function isSupportedImageMediaType(mediaType: string): mediaType is SupportedImageMediaType {
  return (
    mediaType === 'image/jpeg' ||
    mediaType === 'image/png' ||
    mediaType === 'image/gif' ||
    mediaType === 'image/webp'
  );
}

/**
 * Create an image block using URL source
 * Works with OpenRouter and Gemini (both support URL and base64)
 */
function createImageBlock(upload: UploadResult): ImageBlockParam | TextBlockParam {
  if (!isSupportedImageMediaType(upload.mediaType)) {
    return {
      type: 'text',
      text: `Attached image available at ${upload.fileUrl}`,
    };
  }

  return {
    type: 'image',
    source: {
      type: 'url',
      url: upload.fileUrl,
    },
  } satisfies ImageBlockParam;
}

/**
 * Create a document block using URL source
 * OpenRouter: Supports PDF URLs directly
 * Gemini: URLs are noted in text (can be fetched and converted to base64 if needed)
 */
function createDocumentBlock(upload: UploadResult): DocumentBlockParam {
  const source: URLPDFSource = {
    type: 'url',
    url: upload.fileUrl,
  };

  return {
    type: 'document',
    source,
  } satisfies DocumentBlockParam;
}

export interface MessageAttachmentPayload {
  upload: UploadResult;
  // Note: base64Data can be added if needed for Gemini optimization
  base64Data?: string;
}

/**
 * Build AI-compatible MessageParam from text and optional attachments
 * Creates properly typed content blocks for images, documents, and text
 * Uses public URLs for file attachments (can be extended with base64)
 *
 * This format works with:
 * - OpenRouter (all models including Claude, GPT, etc.)
 * - Gemini (converted to appropriate format by GeminiService)
 * - Claude Agent SDK (if still in use)
 *
 * @param text - The text content of the message
 * @param attachments - Optional array of file attachments (images or PDFs)
 * @returns MessageParam with properly structured content blocks
 *
 * @example
 * // Text only
 * buildMessageParam("Hello, AI!");
 *
 * @example
 * // Text with single image (URL-based)
 * buildMessageParam("Analyze this image", [{ upload: uploadResult }]);
 *
 * @example
 * // Text with multiple files (URL-based)
 * buildMessageParam("Review these documents", [attachment1, attachment2]);
 *
 * @example
 * // With base64 data for Gemini optimization
 * buildMessageParam("Check this image", [
 *   { upload: uploadResult, base64Data: "iVBORw0KGgo..." }
 * ]);
 */
export function buildMessageParam(
  text: string,
  attachments?: MessageAttachmentPayload[]
): MessageParam {
  const contentBlocks: Array<TextBlockParam | ImageBlockParam | DocumentBlockParam> = [];

  // Add text block if present
  if (text.trim()) {
    const textBlock: TextBlockParam = {
      type: 'text',
      text: text.trim(),
    };
    contentBlocks.push(textBlock);
  }

  // Add image or document blocks for all attachments
  if (attachments && attachments.length > 0) {
    for (const attachment of attachments) {
      const { upload, base64Data } = attachment;

      if (upload.fileType === 'image') {
        // If base64Data is provided, use it for better Gemini compatibility
        if (base64Data) {
          const imageBlock: ImageBlockParam = {
            type: 'image',
            source: {
              type: 'base64',
              media_type: upload.mediaType as SupportedImageMediaType,
              data: base64Data,
            },
          };
          contentBlocks.push(imageBlock);
        } else {
          // Otherwise use URL (works with OpenRouter, converted by Gemini)
          const imageBlock = createImageBlock(upload);
          contentBlocks.push(imageBlock);
        }
      } else if (upload.fileType === 'document') {
        // For documents, prefer base64 for Gemini
        if (base64Data) {
          const documentBlock: DocumentBlockParam = {
            type: 'document',
            source: {
              type: 'base64',
              media_type: 'application/pdf',
              data: base64Data,
            },
          };
          contentBlocks.push(documentBlock);
        } else {
          // Otherwise use URL (works with OpenRouter)
          const documentBlock = createDocumentBlock(upload);
          contentBlocks.push(documentBlock);
        }
      }
    }
  }

  return {
    role: 'user',
    content: contentBlocks,
  };
}

/**
 * Helper function to fetch a URL and convert to base64
 * Useful for optimizing Gemini requests with local file data
 *
 * @param url - Public URL to fetch
 * @returns Base64-encoded data
 *
 * @example
 * const base64 = await fetchAndConvertToBase64(upload.fileUrl);
 * buildMessageParam("Analyze", [{ upload, base64Data: base64 }]);
 */
export async function fetchAndConvertToBase64(url: string): Promise<string> {
  try {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to fetch ${url}: ${response.statusText}`);
    }

    const arrayBuffer = await response.arrayBuffer();
    const buffer = Buffer.from(arrayBuffer);
    return buffer.toString('base64');
  } catch (error) {
    console.error('Error converting URL to base64:', error);
    throw error;
  }
}

/**
 * Build message with base64 optimization for Gemini
 * Fetches URLs and converts to base64 for better Gemini performance
 *
 * @param text - The text content
 * @param attachments - File attachments
 * @returns MessageParam optimized for Gemini
 *
 * @example
 * const message = await buildMessageWithBase64("Analyze", attachments);
 */
export async function buildMessageWithBase64(
  text: string,
  attachments?: MessageAttachmentPayload[]
): Promise<MessageParam> {
  if (!attachments || attachments.length === 0) {
    return buildMessageParam(text);
  }

  // Convert URL attachments to base64
  const optimizedAttachments = await Promise.all(
    attachments.map(async (attachment) => {
      // Skip if already has base64
      if (attachment.base64Data) {
        return attachment;
      }

      try {
        const base64Data = await fetchAndConvertToBase64(attachment.upload.fileUrl);
        return { ...attachment, base64Data };
      } catch (error) {
        console.warn('Failed to convert to base64, using URL:', error);
        return attachment;
      }
    })
  );

  return buildMessageParam(text, optimizedAttachments);
}

/**
 * Build a system message (for models that support system messages)
 * Some providers prefer system messages over user messages with special instructions
 *
 * @param systemPrompt - System instruction text
 * @returns MessageParam with system role
 *
 * @example
 * const systemMsg = buildSystemMessage("You are a helpful coding assistant.");
 */
export function buildSystemMessage(systemPrompt: string): MessageParam {
  return {
    role: 'system' as any, // TypeScript doesn't include 'system' in MessageParam by default
    content: systemPrompt,
  };
}

/**
 * Build an assistant message (for conversation history)
 * Used when reconstructing multi-turn conversations
 *
 * @param text - Assistant's response text
 * @returns MessageParam with assistant role
 *
 * @example
 * const assistantMsg = buildAssistantMessage("Here's the solution...");
 */
export function buildAssistantMessage(text: string): MessageParam {
  return {
    role: 'assistant',
    content: text,
  };
}

/**
 * Build a conversation history array
 * Useful for maintaining context across multiple turns
 *
 * @param turns - Array of conversation turns
 * @returns Array of MessageParam objects
 *
 * @example
 * const history = buildConversationHistory([
 *   { role: 'user', content: 'Hello' },
 *   { role: 'assistant', content: 'Hi there!' },
 *   { role: 'user', content: 'Help me code' },
 * ]);
 */
export function buildConversationHistory(
  turns: Array<{ role: 'user' | 'assistant' | 'system'; content: string }>
): MessageParam[] {
  return turns.map((turn) => ({
    role: turn.role,
    content: turn.content,
  }));
}