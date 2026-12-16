import { useCallback, useState } from "react";
import type { ApplicantProfile } from "@shared/types";
import {
  DEFAULT_PROFILE,
  profileToDraft,
  type ApplicantDraft,
} from "../domain/applicant";

const STORAGE_KEY = "creditwise.session_profile.v1";

function loadInitialDraft(): ApplicantDraft {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return profileToDraft(DEFAULT_PROFILE);
    }
    const parsed = JSON.parse(raw) as Partial<ApplicantDraft>;
    return {
      ...profileToDraft(DEFAULT_PROFILE),
      ...parsed,
    };
  } catch {
    return profileToDraft(DEFAULT_PROFILE);
  }
}

export function useSessionProfile() {
  const [draft, setDraftState] = useState<ApplicantDraft>(loadInitialDraft);

  const persist = useCallback((next: ApplicantDraft) => {
    try {
      window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // sessionStorage disabled or unavailable; stay cleanly in memory
    }
  }, []);

  const setDraft = useCallback(
    (updater: ApplicantDraft | ((prev: ApplicantDraft) => ApplicantDraft)) => {
      setDraftState((prev) => {
        const next = typeof updater === "function" ? updater(prev) : updater;
        persist(next);
        return next;
      });
    },
    [persist],
  );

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
