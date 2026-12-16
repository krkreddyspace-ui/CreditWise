import { useCallback, useState } from "react";
import type { ApplicantProfile } from "@shared/types";
import {
  DEFAULT_PROFILE,
  profileToDraft,
  type ApplicantDraft,
} from "../domain/applicant";

// Keep the applicant only in memory while switching between console views.
export function useSessionProfile() {
  const [draft, setDraft] = useState<ApplicantDraft>(() => profileToDraft(DEFAULT_PROFILE));

  const loadProfile = useCallback(
    (profile: ApplicantProfile) => {
      const next = profileToDraft(profile);
      setDraft(next);
      return next;
    },
    [setDraft],
  );

  return { draft, setDraft, loadProfile };
}
