"use client";

import { useEffect, useState } from "react";
import { copy, download } from "@/lib/shareCard";

/**
 * "Share image" button: renders a 1200×675 card on demand and shows it in a
 * preview with Download / Copy buttons.
 */
export function ShareImage({
  render,
  filename,
  label = "Share image",
}: {
  render: () => Promise<HTMLCanvasElement>;
  filename: string;
  label?: string;
}) {
  const [canvas, setCanvas] = useState<HTMLCanvasElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const url = canvas ? canvas.toDataURL("image/png") : null;

  useEffect(() => {
    if (!canvas) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setCanvas(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [canvas]);

  const open = async () => {
    setBusy(true);
    setStatus(null);
    try {
      setCanvas(await render());
    } catch (e) {
      window.alert(`Couldn’t build the image: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <button className="btn" onClick={open} disabled={busy}>
        {busy ? "Rendering…" : label}
      </button>
      {canvas && url && (
        <div className="share-overlay" role="dialog" aria-label="Share image" onClick={() => setCanvas(null)}>
          <div className="share-modal" onClick={(e) => e.stopPropagation()}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={url} alt="Share graphic preview" />
            <div className="share-actions">
              <span className="dim">1200 × 675 PNG</span>
              {status && <span className="dim">{status}</span>}
              <button
                className="btn"
                onClick={async () => setStatus((await copy(canvas)) ? "Copied to clipboard" : "Copy isn’t supported here: use Download")}
              >
                Copy
              </button>
              <button className="btn primary" onClick={() => download(canvas, filename)}>
                Download
              </button>
              <button className="btn" onClick={() => setCanvas(null)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
