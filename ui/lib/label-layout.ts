// Layout of the category watermark labels of the memory graph, kept apart from
// D3 so it can be tested: many categories on one ring (cairn's per-project
// groups, ~11 on a half circle) used to get the full 60° sector each and a
// label never smaller than 28px, so neighbouring labels sat on top of each other.

/** A category as the seed layout sees it: its angle and its ring (tier). */
export interface SectorCategory {
  id: string
  angle: number
  tier: number
}

/** Widest sector a category spreads its items over (the old fixed value). */
export const MAX_SECTOR = Math.PI / 3

const SAME_RING = 0.05

/**
 * The sector of each category: the old 60°, narrowed to the angular distance to
 * the nearest other category on the same ring, so neighbouring categories do
 * not spread into each other.
 */
export function sectorWidths(categories: SectorCategory[]): Map<string, number> {
  const widths = new Map<string, number>()
  for (const cat of categories) {
    let width = MAX_SECTOR
    for (const other of categories) {
      if (other.id === cat.id || Math.abs(other.tier - cat.tier) > SAME_RING) continue
      width = Math.min(width, angularDistance(cat.angle, other.angle))
    }
    widths.set(cat.id, width)
  }
  return widths
}

function angularDistance(a: number, b: number): number {
  const d = Math.abs(a - b) % (2 * Math.PI)
  return Math.min(d, 2 * Math.PI - d)
}

/** A label to place: the centre and size of its category's region. */
export interface LabelRequest {
  id: string
  text: string
  /** Bigger categories are placed first and keep their spot. */
  weight: number
  cx: number
  cy: number
  regionW: number
  regionH: number
}

export interface PlacedLabel {
  id: string
  x: number
  y: number
  fontSize: number
}

export const MIN_FONT = 12
export const MAX_FONT = 120
/** Estimated em-width of one character, letter-spacing included, when the text cannot be measured. */
const CHAR_EM = 0.78
const SHRINK = 0.85
const NUDGES = 16
/** Gap kept between two labels, in px. */
const GAP = 4

/** Width of `text` at a 1px font: measured in the drawn SVG, else estimated. */
export type MeasureEm = (text: string) => number

export const estimateEm: MeasureEm = text => text.length * CHAR_EM

interface Box {
  x0: number
  y0: number
  x1: number
  y1: number
}

/** Size of the count line drawn under a watermark of `fontSize` (memory-graph.tsx). */
export const countFont = (fontSize: number) => Math.max(13, fontSize * 0.2)

/** Box of the label block: the watermark centred on y, the count line 0.65em below it. */
export function blockBox(em: number, x: number, y: number, fontSize: number): Box {
  const halfW = (em * fontSize) / 2
  return {
    x0: x - halfW - GAP, x1: x + halfW + GAP,
    y0: y - fontSize * 0.45 - GAP, y1: y + fontSize * 0.65 + countFont(fontSize) * 0.6 + GAP,
  }
}

function overlaps(a: Box, b: Box): boolean {
  return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1
}

/**
 * Places the labels so that no two overlap where that can be helped: each gets
 * the font its region fits (between MIN_FONT and MAX_FONT) and is kept inside
 * [0, width]×[0, height]; a label that hits one already placed shrinks, and at
 * MIN_FONT moves up or down in steps of its own height. A label with no free
 * spot keeps its (clamped) centre.
 */
export function placeLabels(
  labels: LabelRequest[],
  width: number,
  height: number,
  measure: MeasureEm = estimateEm,
): PlacedLabel[] {
  const order = [...labels].sort((a, b) => b.weight - a.weight || a.id.localeCompare(b.id))
  const taken: Box[] = []
  const placed = new Map<string, PlacedLabel>()
  for (const label of order) {
    const em = measure(label.text)
    const fitsW = label.regionW / em
    const fitsH = label.regionH * 0.35
    // Never wider than the canvas, whatever the region says.
    let fontSize = Math.max(MIN_FONT, Math.min(MAX_FONT, fitsW, fitsH, (width - 2 * GAP) / em))
    const at = (y: number, size: number) => {
      const halfW = (em * size) / 2 + GAP
      const x = Math.max(halfW, Math.min(width - halfW, label.cx))
      return { x, box: blockBox(em, x, y, size) }
    }
    const free = (y: number, size: number) => {
      const { box } = at(y, size)
      return box.y0 >= 0 && box.y1 <= height && !taken.some(t => overlaps(t, box))
    }
    while (!free(label.cy, fontSize) && fontSize > MIN_FONT) {
      fontSize = Math.max(MIN_FONT, fontSize * SHRINK)
    }
    let y = label.cy
    if (!free(y, fontSize)) {
      const { box } = at(y, fontSize)
      const step = (box.y1 - box.y0) / 2
      for (let k = 1; k <= NUDGES; k++) {
        if (free(label.cy + k * step, fontSize)) { y = label.cy + k * step; break }
        if (free(label.cy - k * step, fontSize)) { y = label.cy - k * step; break }
      }
    }
    const { x, box } = at(y, fontSize)
    taken.push(box)
    placed.set(label.id, { id: label.id, x, y, fontSize })
  }
  return labels.map(l => placed.get(l.id) as PlacedLabel)
}
