"use client";

import { useMemo, useRef, useState } from "react";
import { useModal } from "@/lib/useModal";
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
  // Encode once per rendered card, not on every re-render (e.g. the status line).
  const url = useMemo(() => (canvas ? canvas.toDataURL("image/png") : null), [canvas]);
  const box = useRef<HTMLDivElement>(null);
  const dl = useRef<HTMLButtonElement>(null);
  useModal(!!canvas, () => setCanvas(null), box, dl);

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
        <div className="share-overlay" onClick={() => setCanvas(null)}>
          <div
            className="share-modal"
            ref={box}
            role="dialog"
            aria-modal="true"
            aria-label="Share image"
            onClick={(e) => e.stopPropagation()}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={url} alt="Share graphic preview" />
            <div className="share-actions">
              <span className="dim">1200 × 675 PNG</span>
              <span className="dim" role="status">
                {status}
              </span>
              <button
                className="btn"
                onClick={async () => setStatus((await copy(canvas)) ? "Copied to clipboard" : "Copy isn’t supported here: use Download")}
              >
                Copy
              </button>
              <button className="btn primary" ref={dl} onClick={() => download(canvas, filename)}>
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
