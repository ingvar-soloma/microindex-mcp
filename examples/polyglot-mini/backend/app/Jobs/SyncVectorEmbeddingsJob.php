<?php

declare(strict_types=1);

namespace App\Jobs;

use App\Services\AiWorkerClient;
use DateTimeInterface;
use Illuminate\Bus\Queueable;
use Illuminate\Contracts\Queue\ShouldQueue;
use Illuminate\Foundation\Bus\Dispatchable;
use Illuminate\Queue\InteractsWithQueue;
use Illuminate\Queue\SerializesModels;
use Illuminate\Support\Facades\Log;
use Throwable;

/**
 * Synchronizes changed AST code chunks with the Python AI worker vector pipeline.
 */
final class SyncVectorEmbeddingsJob implements ShouldQueue
{
    use Dispatchable;
    use InteractsWithQueue;
    use Queueable;
    use SerializesModels;

    public int $tries = 5;
    public int $timeout = 120;

    /**
     * @param array<int, array{file_path: string, content: string, node_type: string, start_line: int, end_line: int}> $chunks
     */
    public function __construct(
        public readonly string $repositorySlug,
        public readonly array $chunks,
        public readonly string $embeddingProvider = 'local',
    ) {
    }

    /**
     * Exponential backoff schedule (in seconds) between failed AI worker retries.
     *
     * @return array<int, int>
     */
    public function backoff(): array
    {
        return [10, 30, 90, 240, 600];
    }

    /**
     * Stop retrying permanently after 30 minutes from initial dispatch.
     */
    public function retryUntil(): DateTimeInterface
    {
        return now()->addMinutes(30);
    }

    /**
     * Compute deterministic SHA-256 fingerprint for incremental chunk deduplication.
     */
    public function computeChunkFingerprint(string $relativePath, string $content): string
    {
        return hash('sha256', "{$relativePath}:{$content}");
    }

    /**
     * Execute incremental diff filtering and dispatch changed chunks to the Python reranker/embedder.
     */
    public function handle(AiWorkerClient $aiWorkerClient): void
    {
        $batchPayload = [];
        foreach ($this->chunks as $chunk) {
            $fingerprint = $this->computeChunkFingerprint($chunk['file_path'], $chunk['content']);
            if ($aiWorkerClient->hasFingerprint($this->repositorySlug, $fingerprint)) {
                continue;
            }

            $batchPayload[] = [
                'fingerprint' => $fingerprint,
                'file_path' => $chunk['file_path'],
                'node_type' => $chunk['node_type'],
                'start_line' => $chunk['start_line'],
                'end_line' => $chunk['end_line'],
                'prefixed_text' => "File: {$chunk['file_path']}\n{$chunk['content']}",
            ];
        }

        if ($batchPayload === []) {
            Log::debug('SyncVectorEmbeddingsJob skipped: all chunks unchanged.', [
                'repository' => $this->repositorySlug,
            ]);
            return;
        }

        $this->dispatchBatchToAiWorker($aiWorkerClient, $batchPayload);
    }

    /**
     * Send deduplicated AST chunks in bounded batches of 32 items to the Python worker.
     *
     * @param array<int, array<string, mixed>> $batchPayload
     */
    private function dispatchBatchToAiWorker(AiWorkerClient $client, array $batchPayload): void
    {
        foreach (array_chunk($batchPayload, 32) as $slice) {
            $client->postUpsertEmbeddings([
                'repository' => $this->repositorySlug,
                'provider' => $this->embeddingProvider,
                'chunks' => $slice,
            ]);
        }
    }

    /**
     * Record dead-letter diagnostic telemetry when all retries are exhausted.
     */
    public function failed(Throwable $exception): void
    {
        Log::error('Vector sync job exhausted retries', [
            'repository' => $this->repositorySlug,
            'chunk_count' => count($this->chunks),
            'error' => $exception->getMessage(),
        ]);
    }
}
