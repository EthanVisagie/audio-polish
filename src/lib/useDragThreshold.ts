import { useRef, type MouseEvent as ReactMouseEvent } from "react";

const DRAG_THRESHOLD_PX = 5;

/**
 * Shared native drag threshold handler (5px mouse movement).
 * Prevents accidental drags on click and lets click handlers ignore pointer releases after a drag.
 */
export function useDragThreshold(onDrag: () => void) {
  const draggedRef = useRef(false);
  const onDragRef = useRef(onDrag);
  onDragRef.current = onDrag;

  const onMouseDown = (e: ReactMouseEvent) => {
    if (e.button !== 0) return;
    const startX = e.clientX;
    const startY = e.clientY;
    draggedRef.current = false;

    const cleanup = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", cleanup);
      window.removeEventListener("blur", cleanup);
    };

    const onMove = (ev: MouseEvent) => {
      if (Math.hypot(ev.clientX - startX, ev.clientY - startY) >= DRAG_THRESHOLD_PX) {
        draggedRef.current = true;
        cleanup();
        onDragRef.current();
      }
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", cleanup);
    window.addEventListener("blur", cleanup);
  };

  const consumeDrag = () => {
    if (draggedRef.current) {
      draggedRef.current = false;
      return true;
    }
    return false;
  };

  return { onMouseDown, consumeDrag };
}
