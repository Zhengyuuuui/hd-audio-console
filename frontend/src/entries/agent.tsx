import "@rare-ui/core/styles.layer.css";
import "../styles/globals.css";
import "../styles/agent.css";
import "../styles/taste.css";

import { useState } from "react";
import { createRoot } from "react-dom/client";

import { I18nProvider, type Locale } from "@/lib/i18n";
import { initSystemTheme } from "@/lib/theme";
import { AgentWindow } from "@/windows/AgentWindow";

document.documentElement.dataset.window = "agent";
initSystemTheme();

function Root() {
  const [locale, setLocale] = useState<Locale>(() =>
    navigator.language.toLowerCase().startsWith("en") ? "en" : "zh"
  );
  return (
    <I18nProvider locale={locale}>
      <AgentWindow onLocale={setLocale} />
    </I18nProvider>
  );
}

createRoot(document.getElementById("root")!).render(<Root />);
