import type { OllamaModelInfo } from '../types/api';

export interface PartitionedOllamaModels {
  embeddingModels: OllamaModelInfo[];
  completionModels: OllamaModelInfo[];
  unclassifiedModels: OllamaModelInfo[];
}

/**
 * Group dynamically discovered Ollama models by the capabilities reported
 * by Ollama's `/api/show` endpoint (no hardcoded model names).
 *
 * Models without reported capabilities are kept in `unclassifiedModels`
 * so users on older Ollama versions or custom builds are never locked out.
 */
export function partitionOllamaModels(
  models: OllamaModelInfo[],
): PartitionedOllamaModels {
  const embeddingModels: OllamaModelInfo[] = [];
  const completionModels: OllamaModelInfo[] = [];
  const unclassifiedModels: OllamaModelInfo[] = [];

  for (const model of models) {
    if (model.supports_embedding) {
      embeddingModels.push(model);
    }
    if (model.supports_completion) {
      completionModels.push(model);
    }
    if (model.capabilities.length === 0) {
      unclassifiedModels.push(model);
    }
  }

  return { embeddingModels, completionModels, unclassifiedModels };
}
