import { useCallback, useEffect, useMemo, useState } from "react";

export function useRateLimitCountdown() {
  const [remainingSeconds, setRemainingSeconds] = useState(0);

  useEffect(() => {
    if (remainingSeconds <= 0) {
      return;
    }
    const timer = window.setInterval(() => {
      setRemainingSeconds((prev) => (prev <= 1 ? 0 : prev - 1));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [remainingSeconds]);

  const startCountdown = useCallback((seconds: number) => {
    setRemainingSeconds(Math.max(1, Math.ceil(seconds)));
  }, []);

  const clearCountdown = useCallback(() => {
    setRemainingSeconds(0);
  }, []);

  return useMemo(
    () => ({ remainingSeconds, startCountdown, clearCountdown }),
    [remainingSeconds, startCountdown, clearCountdown],
  );
}
