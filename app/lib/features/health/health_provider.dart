import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/api_client.dart';

/// Parsed response from GET /health.
class HealthStatus {
  const HealthStatus({
    required this.status,
    required this.service,
    required this.database,
  });

  factory HealthStatus.fromJson(Map<String, dynamic> json) {
    return HealthStatus(
      status: json['status'] as String? ?? 'unknown',
      service: json['service'] as String? ?? 'fax-backend',
      database: json['database'] as String? ?? 'unknown',
    );
  }

  final String status;
  final String service;
  final String database;

  bool get isOk => status.toLowerCase() == 'ok';
}

/// Calls GET /health on the backend.
final healthCheckProvider = FutureProvider<HealthStatus>((ref) async {
  final dio = ref.watch(dioProvider);
  final response = await dio.get<Map<String, dynamic>>('/health');
  final data = response.data ?? <String, dynamic>{};
  return HealthStatus.fromJson(data);
});
