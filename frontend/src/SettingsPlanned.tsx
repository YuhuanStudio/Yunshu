import Cloud from "./settings/Cloud";
import Connectors from "./settings/Connectors";
import Hosts from "./settings/Hosts";
import Skills from "./settings/Skills";

export type PlannedSection = "cloud" | "connectors" | "skills" | "hosts";

/** Settings of what is still to be connected: cloud models, sign-ins, skills and SSH hosts. */
export default function SettingsPlanned({
  section,
}: {
  section: PlannedSection;
}) {
  if (section === "cloud") return <Cloud />;
  if (section === "connectors") return <Connectors />;
  if (section === "skills") return <Skills />;
  return <Hosts />;
}
