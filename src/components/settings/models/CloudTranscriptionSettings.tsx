import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands, type SecretMap } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { toast } from "sonner";
import { ApiKeyField } from "../PostProcessingSettingsApi/ApiKeyField";
import { BaseUrlField } from "../PostProcessingSettingsApi/BaseUrlField";
import { Dropdown, SettingContainer, SettingsGroup } from "@/components/ui";

interface CloudTextFieldProps {
  value: string;
  onBlur: (value: string) => void;
  disabled: boolean;
  placeholder: string;
}

const CloudTextField: React.FC<CloudTextFieldProps> = ({
  value,
  onBlur,
  disabled,
  placeholder,
}) => {
  const [draft, setDraft] = useState(value);

  React.useEffect(() => {
    setDraft(value);
  }, [value]);

  return (
    <input
      type="text"
      value={draft}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={() => onBlur(draft)}
      placeholder={placeholder}
      disabled={disabled}
      className="px-2 py-1 text-sm font-semibold bg-mid-gray/10 border border-mid-gray/80 rounded-md text-start transition-all duration-150 min-w-[320px] flex-1 disabled:opacity-60 disabled:cursor-not-allowed hover:bg-logo-primary/10 hover:border-logo-primary focus:outline-none focus:bg-logo-primary/20 focus:border-logo-primary"
    />
  );
};

export const CloudTranscriptionSettings: React.FC = () => {
  const { t } = useTranslation();
  const { getSetting, refreshSettings } = useSettings();
  const [saving, setSaving] = useState<string | null>(null);

  const provider = getSetting("cloud_transcription_provider") || "openai";
  const keys = (getSetting("cloud_transcription_api_keys") || {}) as SecretMap;
  const models = getSetting("cloud_transcription_models") || {};
  const endpoints = getSetting("cloud_transcription_endpoints") || {};

  const providerOptions = useMemo(
    () => [
      {
        value: "openai",
        label: t("settings.models.cloud.providers.openai"),
      },
      {
        value: "google",
        label: t("settings.models.cloud.providers.google"),
      },
      {
        value: "nvidia",
        label: t("settings.models.cloud.providers.nvidia"),
      },
    ],
    [t],
  );

  const save = async (field: string, action: () => Promise<unknown>) => {
    setSaving(field);
    try {
      const result = await action();
      if (
        typeof result === "object" &&
        result !== null &&
        "status" in result &&
        result.status === "error"
      ) {
        const errorResult = result as { status: "error"; error: unknown };
        toast.error(String(errorResult.error));
        return;
      }
      await refreshSettings();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    } finally {
      setSaving(null);
    }
  };

  const updateProvider = (value: string) =>
    void save("provider", () =>
      commands.changeCloudTranscriptionProviderSetting(value),
    );

  const updateApiKey = (value: string) =>
    void save(`api-key:${provider}`, () =>
      commands.changeCloudTranscriptionApiKeySetting(provider, value),
    );

  const updateModel = (value: string) =>
    void save(`model:${provider}`, () =>
      commands.changeCloudTranscriptionModelSetting(provider, value),
    );

  const updateEndpoint = (value: string) =>
    void save(`endpoint:${provider}`, () =>
      commands.changeCloudTranscriptionEndpointSetting(provider, value),
    );

  const showEndpoint = provider === "openai" || provider === "nvidia";

  return (
    <SettingsGroup
      title={t("settings.models.cloud.title")}
      description={t("settings.models.cloud.description")}
    >
      <SettingContainer
        title={t("settings.models.cloud.provider.title")}
        description={t("settings.models.cloud.provider.description")}
        descriptionMode="tooltip"
        layout="horizontal"
        grouped={true}
      >
        <Dropdown
          options={providerOptions}
          selectedValue={provider}
          onSelect={updateProvider}
          disabled={saving === "provider"}
          className="min-w-[260px]"
        />
      </SettingContainer>

      <SettingContainer
        title={t("settings.models.cloud.apiKey.title")}
        description={t("settings.models.cloud.apiKey.description")}
        descriptionMode="tooltip"
        layout="horizontal"
        grouped={true}
      >
        <ApiKeyField
          value={keys[provider] || ""}
          onBlur={updateApiKey}
          disabled={saving === `api-key:${provider}`}
          placeholder={t("settings.models.cloud.apiKey.placeholder")}
        />
      </SettingContainer>

      <SettingContainer
        title={t("settings.models.cloud.model.title")}
        description={t("settings.models.cloud.model.description")}
        descriptionMode="tooltip"
        layout="horizontal"
        grouped={true}
      >
        <CloudTextField
          value={models[provider] || ""}
          onBlur={updateModel}
          disabled={saving === `model:${provider}`}
          placeholder={t("settings.models.cloud.model.placeholder")}
        />
      </SettingContainer>

      {showEndpoint && (
        <SettingContainer
          title={t("settings.models.cloud.endpoint.title")}
          description={t("settings.models.cloud.endpoint.description")}
          descriptionMode="tooltip"
          layout="horizontal"
          grouped={true}
        >
          <BaseUrlField
            value={endpoints[provider] || ""}
            onBlur={updateEndpoint}
            disabled={saving === `endpoint:${provider}`}
            placeholder={t("settings.models.cloud.endpoint.placeholder")}
          />
        </SettingContainer>
      )}
    </SettingsGroup>
  );
};
