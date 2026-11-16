import type { Metadata } from "next";
import { FreeAgentsView } from "@/components/FreeAgentsView";

export const metadata: Metadata = { title: "Free agents · Diamond Projections" };

export default function FreeAgentsPage() {
  return <FreeAgentsView />;
}
