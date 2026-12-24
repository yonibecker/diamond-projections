import type { Metadata } from "next";
import { PlayerView } from "@/components/PlayerView";

export const metadata: Metadata = { title: "Player · Diamond Projections" };

export default function PlayerPage() {
  return <PlayerView />;
}
