import Connectors from "./settings/Connectors";
import Skills from "./settings/Skills";

export type PlannedSection = "connectors" | "skills";

/** Settings of what is still to be connected: sign-ins and skills. */
export default function SettingsPlanned({
  section,
}: {
  section: PlannedSection;
}) {
  if (section === "connectors") return <Connectors />;
  return <Skills />;
}
