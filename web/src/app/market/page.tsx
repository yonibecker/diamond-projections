import type { Metadata } from "next";
import { MarketView } from "@/components/MarketView";

export const metadata: Metadata = { title: "Market · Diamond Projections" };

export default function MarketPage() {
  return <MarketView />;
}
