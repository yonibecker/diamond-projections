import type { Metadata } from "next";
import { DecisionsView } from "@/components/DecisionsView";

export const metadata: Metadata = { title: "Decisions · Diamond Projections" };

export default function DecisionsPage() {
  return <DecisionsView />;
}
