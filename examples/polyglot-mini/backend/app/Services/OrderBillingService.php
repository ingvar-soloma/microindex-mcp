<?php

declare(strict_types=1);

namespace App\Services;

use App\Exceptions\BillingConflictException;
use App\Models\Order;
use App\Models\PaymentTransaction;
use Illuminate\Support\Facades\DB;
use Illuminate\Support\Facades\Log;

/**
 * Handles invoice totals, idempotent payment capture, refunds, and webhook verification.
 */
final class OrderBillingService
{
    private const MAX_WEBHOOK_TOLERANCE_SECONDS = 300;
    private const DEFAULT_VAT_RATE = 0.20;

    public function __construct(
        private readonly string $webhookSigningSecret,
        private readonly string $gatewayAccountId,
    ) {
    }

    /**
     * Compute subtotal, VAT tax amount, and grand total in minor currency units (cents).
     *
     * @param array<int, array{unit_price_cents: int, quantity: int, tax_exempt?: bool}> $lineItems
     * @return array{subtotal_cents: int, tax_cents: int, total_cents: int, currency: string}
     */
    public function calculateInvoiceTotals(array $lineItems, string $countryCode = 'GB', string $currency = 'USD'): array
    {
        $subtotal = 0;
        $taxableSubtotal = 0;
        $vatRate = $countryCode === 'US' ? 0.0 : self::DEFAULT_VAT_RATE;

        foreach ($lineItems as $item) {
            $qty = max(1, (int) $item['quantity']);
            $lineAmount = (int) $item['unit_price_cents'] * $qty;
            $subtotal += $lineAmount;
            if (empty($item['tax_exempt'])) {
                $taxableSubtotal += $lineAmount;
            }
        }

        $taxCents = (int) round($taxableSubtotal * $vatRate);
        return [
            'subtotal_cents' => $subtotal,
            'tax_cents' => $taxCents,
            'total_cents' => $subtotal + $taxCents,
            'currency' => strtoupper($currency),
        ];
    }

    /**
     * Capture an authorized payment using an idempotency key to prevent double charges.
     */
    public function captureAuthorizedPayment(Order $order, string $paymentIntentId, string $idempotencyKey): PaymentTransaction
    {
        return DB::transaction(function () use ($order, $paymentIntentId, $idempotencyKey): PaymentTransaction {
            $existing = PaymentTransaction::query()
                ->where('idempotency_key', $idempotencyKey)
                ->first();

            if ($existing !== null) {
                return $existing;
            }

            if ($order->isPaid()) {
                throw new BillingConflictException("Order {$order->id} is already settled.");
            }

            $tx = PaymentTransaction::create([
                'order_id' => $order->id,
                'gateway_account_id' => $this->gatewayAccountId,
                'payment_intent_id' => $paymentIntentId,
                'idempotency_key' => $idempotencyKey,
                'amount_cents' => $order->total_cents,
                'status' => 'captured',
            ]);

            $order->markAsPaid($tx->id);
            Log::info('Payment captured', ['order_id' => $order->id, 'tx_id' => $tx->id]);
            return $tx;
        });
    }

    /**
     * Issue a partial or full refund for a captured transaction.
     */
    public function issueRefund(PaymentTransaction $transaction, int $amountCents, string $reason): PaymentTransaction
    {
        if ($amountCents <= 0 || $amountCents > $transaction->refundableBalanceCents()) {
            throw new BillingConflictException('Requested refund amount exceeds refundable balance.');
        }

        return DB::transaction(function () use ($transaction, $amountCents, $reason): PaymentTransaction {
            $refundTx = PaymentTransaction::create([
                'order_id' => $transaction->order_id,
                'parent_transaction_id' => $transaction->id,
                'amount_cents' => -$amountCents,
                'status' => 'refunded',
                'metadata' => ['reason' => $reason],
            ]);

            $transaction->increment('refunded_cents', $amountCents);
            return $refundTx;
        });
    }

    /**
     * Verify HMAC-SHA256 webhook signature and reject replayed timestamps.
     */
    public function verifyBillingWebhookSignature(string $rawPayload, string $signatureHeader, int $nowEpoch): bool
    {
        $parts = [];
        foreach (explode(',', $signatureHeader) as $segment) {
            $pair = explode('=', trim($segment), 2);
            if (count($pair) === 2) {
                $parts[$pair[0]] = $pair[1];
            }
        }

        if (!isset($parts['t'], $parts['v1'])) {
            return false;
        }

        $timestamp = (int) $parts['t'];
        if (abs($nowEpoch - $timestamp) > self::MAX_WEBHOOK_TOLERANCE_SECONDS) {
            return false;
        }

        $signedPayload = "{$timestamp}.{$rawPayload}";
        $expectedSignature = hash_hmac('sha256', $signedPayload, $this->webhookSigningSecret);
        return hash_equals($expectedSignature, $parts['v1']);
    }
}
