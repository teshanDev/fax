import 'package:dio/dio.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:fax_app/core/api_client.dart';
import 'package:fax_app/main.dart';

class _FakeHealthAdapter implements HttpClientAdapter {
  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<List<int>>? requestStream,
    Future<void>? cancelFuture,
  ) async {
    return ResponseBody.fromString(
      '{"status":"ok","service":"fax-backend","database":"connected"}',
      200,
      headers: {
        Headers.contentTypeHeader: [Headers.jsonContentType],
      },
    );
  }

  @override
  void close({bool force = false}) {}
}

void main() {
  testWidgets('Displays Backend OK when GET /health succeeds', (tester) async {
    final dio = Dio(BaseOptions(baseUrl: 'http://localhost:8000'));
    dio.httpClientAdapter = _FakeHealthAdapter();

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          dioProvider.overrideWithValue(dio),
        ],
        child: const FaxApp(),
      ),
    );

    await tester.pumpAndSettle();

    expect(find.text('Backend OK'), findsOneWidget);
  });
}
