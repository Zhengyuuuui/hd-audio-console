/* Model service panel: online API only (Base URL + Key + model). The bundled
 * local engine mode was cut together with the other unused features; the
 * backend also forces provider.mode to "online" during settings
 * normalization, so this panel has no mode switch. */
import { InfoBadge, PanelCard, type Tone } from "@/components/settings/ui";
import { OnlinePanel } from "@/components/settings/provider/OnlinePanel";
import { useSettingsForm } from "@/hooks/useSettingsForm";
import { useI18n } from "@/lib/i18n";
import type { EngineStatus } from "@/lib/settings/types";

/** Engine status → service badge copy (legacy web/settings.js:559-595). */
export function providerBadge(engine: EngineStatus): { tone: Tone; key: string } {
  if (engine.mode === "local") {
    if (engine.localState === "ready") {
      return { tone: "ok", key: "settings.provider.localRunning" };
    }
    if (engine.localState === "starting") {
      return { tone: "warn", key: "settings.provider.localStarting" };
    }
    if (engine.localState === "error") {
      return { tone: "error", key: "settings.provider.localError" };
    }
    if (engine.engineAvailable) {
      return { tone: "muted", key: "settings.provider.localStopped" };
    }
    return { tone: "warn", key: "settings.provider.localNoEngine" };
  }
  if (engine.ready) return { tone: "ok", key: "settings.provider.onlineReady" };
  if (engine.onlineConfigured) {
    return { tone: "warn", key: "settings.provider.onlineUnverified" };
  }
  return { tone: "warn", key: "settings.provider.onlineUnconfigured" };
}

export function ProviderPanel({ hidden }: { hidden?: boolean }) {
  const form = useSettingsForm();
  const { t } = useI18n();
  const engine = form.state?.engine;
  const badge = engine ? providerBadge(engine) : null;

  return (
    <div className="st-panel" data-panel="provider" aria-labelledby="workspace-title" hidden={hidden}>
      <PanelCard>
        <div className="st-provider-head">
          {badge ? (
            <InfoBadge
              id="provider-badge"
              data-testid="provider-badge"
              tone={badge.tone}
            >
              {t(badge.key)}
            </InfoBadge>
          ) : null}
        </div>
      </PanelCard>

      <div id="provider-online">
        <PanelCard>
          <OnlinePanel />
        </PanelCard>
      </div>
    </div>
  );
}
