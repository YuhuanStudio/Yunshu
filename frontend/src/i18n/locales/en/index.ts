import adminKey from "./adminKey.ts";
import core from "./core.ts";
import agent from "./agent.ts";
import logs from "./logs.ts";
import playground from "./playground.ts";
import qa from "./qa.ts";
import service from "./service.ts";
import settingdesc from "./settingdesc.ts";
import studio from "./studio.ts";

// Complete dictionary for key types and the locale/registry validation gate.
export default {
  ...core,
  adminKey,
  agent,
  logs,
  playground,
  qa,
  service,
  settingdesc,
  studio,
};
