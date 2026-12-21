"""Construct the provider selected by the snapshotted configuration."""

from collections.abc import Mapping

from prism.config import ProviderConfig
from prism.providers.base import Provider
from prism.providers.mock import MockChatProvider
from prism.providers.openai_compatible import OpenAICompatibleProvider


def build_provider(
    config: ProviderConfig,
    *,
    mock_answers: Mapping[str, str] | None = None,
) -> Provider:
    if config.kind == "mock":
        return MockChatProvider(config, mock_answers)
    return OpenAICompatibleProvider(config)
