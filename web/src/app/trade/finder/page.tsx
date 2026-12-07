import type { Metadata } from "next";
import { TradeFinderView } from "@/components/TradeFinderView";

export const metadata: Metadata = { title: "Trade finder · Diamond Projections" };

export default function TradeFinderPage() {
  return <TradeFinderView />;
}
