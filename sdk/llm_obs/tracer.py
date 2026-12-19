
"""OTel TracerProvider setup for LLM observability."""

from __future__ import annotations

import atexit

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.grpc.log_exporter import OTLPLogExporter
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor


def _shutdown_provider(provider: TracerProvider) -> None:
    """Flush pending spans and shut down the provider on process exit."""
    try:
        provider.force_flush()
    finally:
        provider.shutdown()


def configure(
    service_name: str = "llm-app",
    otlp_endpoint: str = "http://localhost:4317",
) -> trace.Tracer:
    """Set up a TracerProvider with a batching OTLP exporter and return a Tracer.

    Call once at application startup before creating any callback handlers.
    Export is async/batched — the instrumented app's request path is never blocked.
    """
    resource = Resource.create({SERVICE_NAME: service_name})
    provider = TracerProvider(resource=resource)

    exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    atexit.register(_shutdown_provider, provider)

    # Metrics follow the same OTLP endpoint and are exported periodically.
    metric_exporter = OTLPMetricExporter(endpoint=otlp_endpoint, insecure=True)
    metric_reader = PeriodicExportingMetricReader(
        metric_exporter,
        export_interval_millis=5000,
    )
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[metric_reader],
    )
    from opentelemetry import metrics

    metrics.set_meter_provider(meter_provider)
    atexit.register(meter_provider.shutdown)

    # Export application events to Loki through the collector logs pipeline.
    log_exporter = OTLPLogExporter(endpoint=otlp_endpoint, insecure=True)
    log_provider = LoggerProvider(resource=resource)
    log_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
    from opentelemetry import logs

    logs.set_logger_provider(log_provider)
    atexit.register(log_provider.shutdown)

    return trace.get_tracer(
        "llm_obs",
        schema_url="https://opentelemetry.io/schemas/1.24.0",
    )
