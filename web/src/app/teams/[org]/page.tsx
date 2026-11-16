import type { Metadata } from "next";
import { TeamView } from "@/components/TeamView";
import { ORG_NAMES } from "@/lib/labels";

export async function generateMetadata({ params }: { params: Promise<{ org: string }> }): Promise<Metadata> {
  const org = (await params).org.toUpperCase();
  return { title: `${ORG_NAMES[org] ?? org} · Diamond Projections` };
}

export default function TeamPage() {
  return <TeamView />;
}
