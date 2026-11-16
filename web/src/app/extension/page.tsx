import type { Metadata } from "next";
import { Suspense } from "react";
import { ExtensionView } from "@/components/ExtensionView";

export const metadata: Metadata = { title: "Extensions · Diamond Projections" };

export default function ExtensionPage() {
  return (
    <Suspense fallback={null}>
      <ExtensionView />
    </Suspense>
  );
}
