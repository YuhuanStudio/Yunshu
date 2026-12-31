import {
  Briefcase,
  Code,
  Compass,
  FlaskConical,
  Globe,
  Lightbulb,
  Megaphone,
  Palette,
  PenLine,
  Rocket,
  Search,
  Wrench,
  type LucideIcon,
} from "lucide-react";

export const GROUP_ICONS: Readonly<Record<string, LucideIcon>> = {
  globe: Globe,
  code: Code,
  pen: PenLine,
  search: Search,
  flask: FlaskConical,
  rocket: Rocket,
  palette: Palette,
  bulb: Lightbulb,
  megaphone: Megaphone,
  briefcase: Briefcase,
  compass: Compass,
  wrench: Wrench,
};

export const groupIcon = (id: string | undefined): LucideIcon | undefined =>
  id && Object.hasOwn(GROUP_ICONS, id) ? GROUP_ICONS[id] : undefined;
