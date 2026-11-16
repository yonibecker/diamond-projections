import type { Metadata } from "next";
import { Suspense } from "react";
import { TradeView } from "@/components/TradeView";

export const metadata: Metadata = { title: "Trade · Diamond Projections" };

export default function TradePage() {
  return (
    <Suspense fallback={null}>
      <TradeView />
    </Suspense>
  );
}
