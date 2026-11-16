import type { Metadata } from "next";
import { TeamsView } from "@/components/TeamsView";

export const metadata: Metadata = { title: "Teams · Diamond Projections" };

export default function TeamsPage() {
  return <TeamsView />;
}
