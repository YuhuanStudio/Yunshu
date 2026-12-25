import { useSyncExternalStore } from "react";
import { adminKeyEpoch, subscribeKeyRequest } from "./admin-key.ts";

/** Put in the effect dependencies of a panel that reads with admin rights: it loads again after a key. */
export const useAdminKeyEpoch = () =>
  useSyncExternalStore(subscribeKeyRequest, adminKeyEpoch);
