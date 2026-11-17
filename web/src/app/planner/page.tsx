import type { Metadata } from "next";
import { Suspense } from "react";
import { PlannerView } from "@/components/PlannerView";

export const metadata: Metadata = { title: "Planner · Diamond Projections" };

export default function PlannerPage() {
  return (
    <Suspense fallback={null}>
      <PlannerView />
    </Suspense>
  );
}
