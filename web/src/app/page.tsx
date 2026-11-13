import { Suspense } from "react";
import { RankingsView } from "@/components/RankingsView";

export default function RankingsPage() {
  return (
    <Suspense fallback={null}>
      <RankingsView />
    </Suspense>
  );
}
