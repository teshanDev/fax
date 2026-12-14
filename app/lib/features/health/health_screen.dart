import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/config.dart';
import 'health_provider.dart';

/// Minimal root screen that verifies connectivity with GET /health.
class HealthScreen extends ConsumerWidget {
  const HealthScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final healthAsync = ref.watch(healthCheckProvider);

    return Scaffold(
      appBar: AppBar(
        title: const Text('FAX'),
        actions: [
          IconButton(
            tooltip: 'Recheck backend',
            icon: const Icon(Icons.refresh),
            onPressed: () => ref.invalidate(healthCheckProvider),
          ),
        ],
      ),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: healthAsync.when(
            loading: () => const Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                CircularProgressIndicator(),
                SizedBox(height: 16),
                Text('Checking backend...'),
              ],
            ),
            error: (error, _) => Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.cloud_off, size: 48, color: Colors.redAccent),
                const SizedBox(height: 12),
                Text(
                  'Backend unreachable',
                  style: Theme.of(context).textTheme.headlineSmall,
                ),
                const SizedBox(height: 8),
                Text(
                  AppConfig.apiBaseUrl,
                  style: Theme.of(context).textTheme.bodySmall,
                ),
                const SizedBox(height: 8),
                Text(
                  error.toString(),
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodySmall,
                ),
                const SizedBox(height: 16),
                FilledButton.icon(
                  onPressed: () => ref.invalidate(healthCheckProvider),
                  icon: const Icon(Icons.refresh),
                  label: const Text('Retry'),
                ),
              ],
            ),
            data: (health) => Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  health.isOk ? Icons.check_circle : Icons.warning_amber,
                  size: 56,
                  color: health.isOk ? Colors.green : Colors.orange,
                ),
                const SizedBox(height: 16),
                Text(
                  health.isOk ? 'Backend OK' : 'Backend status: ${health.status}',
                  style: Theme.of(context).textTheme.headlineMedium,
                ),
                const SizedBox(height: 8),
                Text(
                  'Service: ${health.service} • DB: ${health.database}',
                  style: Theme.of(context).textTheme.bodyMedium,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
