'use client';

import { useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { startGlobalProductTour } from '@/components/GuidedTourOverlay';

export default function DemoRedirectPage() {
  const router = useRouter();
  useEffect(() => {
    startGlobalProductTour(router, false);
  }, [router]);

  return (
    <div className="flex min-h-screen items-center justify-center text-sm text-zinc-500">
      Starting cross-portal guided tour…
    </div>
  );
}
