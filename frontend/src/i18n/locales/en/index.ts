import parts from "./parts.ts";
import core from "./core.ts";
import models from "./models.ts";
import overview from "./overview.ts";
import requests from "./requests.ts";
import diagnostics from "./diagnostics.ts";
import api from "./api.ts";
import cache from "./cache.ts";
import keys from "./keys.ts";
import agent from "./agent.ts";
import mcp from "./mcp.ts";
import logs from "./logs.ts";
import playground from "./playground.ts";
import qa from "./qa.ts";
import service from "./service.ts";
import settingdesc from "./settingdesc.ts";
import studio from "./studio.ts";
import work from "./work.ts";
import projects from "./projects.ts";
import groups from "./groups.ts";
import notes from "./notes.ts";
import bench from "./bench.ts";
import providers from "./providers.ts";
import works from "./works.ts";
import defaults from "./defaults.ts";

// Complete dictionary for key types and the locale/registry validation gate.
export default {
  ...core,
  models,
  overview: { ...core.overview, ...overview },
  requests: { ...core.requests, ...requests },
  diagnostics,
  api,
  cache,
  keys,
  parts,
  agent,
  mcp,
  logs,
  playground,
  qa,
  service,
  settingdesc,
  studio,
  work,
  projects,
  groups,
  notes,
  bench,
  providers,
  works,
  defaults,
};
