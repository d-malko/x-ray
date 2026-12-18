import { describe, expect, it } from "vitest"
import { MAX_SECTOR, MIN_FONT, blockBox, estimateEm, placeLabels, sectorWidths, type LabelRequest } from "@/lib/label-layout"

const box = (l: LabelRequest, x: number, y: number, size: number) => blockBox(estimateEm(l.text), x, y, size)

describe("sectorWidths", () => {
  it("keeps 60° for a lone category and narrows crowded ones to the neighbour distance", () => {
    // cairn's human layer: 11 groups on the lower half circle, angle0 + (i+0.5)·π/11.
    const crowded = Array.from({ length: 11 }, (_, i) => ({ id: `h${i}`, angle: (i + 0.5) * Math.PI / 11, tier: 0.5 }))
    const lone = { id: "agent", angle: 1.5 * Math.PI, tier: 0.78 }
    const widths = sectorWidths([...crowded, lone])
    expect(widths.get("agent")).toBe(MAX_SECTOR)
    for (const c of crowded) expect(widths.get(c.id)).toBeCloseTo(Math.PI / 11, 6)
  })

  it("does not narrow by a category on another ring", () => {
    const widths = sectorWidths([
      { id: "a", angle: 0, tier: 0.5 },
      { id: "b", angle: 0.1, tier: 0.78 },
    ])
    expect(widths.get("a")).toBe(MAX_SECTOR)
  })
})

describe("placeLabels", () => {
  it("lets no two of eleven crowded labels overlap", () => {
    // Regions as the old layout left them: centres 40px apart, each region wide.
    const labels: LabelRequest[] = Array.from({ length: 11 }, (_, i) => ({
      id: `g${i}`,
      text: `СЛОВО ВЛАДЕЛЬЦА · ПРОЕКТ-${i}`,
      weight: 1000 - i,
      cx: 300 + i * 40,
      cy: 600,
      regionW: 260,
      regionH: 160,
    }))
    const placed = placeLabels(labels, 1440, 900)
    const boxes = placed.map((p, i) => box(labels[i], p.x, p.y, p.fontSize))
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i], b = boxes[j]
        const hit = a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1
        expect(hit, `${labels[i].id} on ${labels[j].id}`).toBe(false)
      }
    }
    for (const p of placed) expect(p.fontSize).toBeGreaterThanOrEqual(MIN_FONT)
  })

  it("keeps a label near the edge inside the canvas width", () => {
    const l = { id: "edge", text: "СЛОВО ВЛАДЕЛЬЦА · POLYGON", weight: 1, cx: 1430, cy: 400, regionW: 900, regionH: 400 }
    const [p] = placeLabels([l], 1440, 900)
    const b = box(l, p.x, p.y, p.fontSize)
    expect(b.x0).toBeGreaterThanOrEqual(0)
    expect(b.x1).toBeLessThanOrEqual(1440)
  })

  it("uses the measured width: a wider measure gives a smaller font", () => {
    const l = { id: "m", text: "ПРОЕКТ", weight: 1, cx: 400, cy: 400, regionW: 300, regionH: 900 }
    const [narrow] = placeLabels([l], 1440, 900, () => 3)
    const [wide] = placeLabels([l], 1440, 900, () => 6)
    expect(wide.fontSize).toBeLessThan(narrow.fontSize)
  })

  it("fits a narrow region below the old 28px floor and keeps a lone label at its centre", () => {
    const [p] = placeLabels(
      [{ id: "x", text: "ЗАМЕТКИ АГЕНТОВ · CAIRN2", weight: 1, cx: 300, cy: 200, regionW: 150, regionH: 300 }],
      1440,
      900,
    )
    expect(p.fontSize).toBeLessThan(28)
    expect(p.fontSize).toBeGreaterThanOrEqual(MIN_FONT)
    expect([p.x, p.y]).toEqual([300, 200])
  })

  it("gives the bigger category its spot and moves the smaller one", () => {
    const base = { text: "ПРОЕКТ", cx: 400, cy: 400, regionW: 200, regionH: 200 }
    const placed = placeLabels([{ ...base, id: "small", weight: 1 }, { ...base, id: "big", weight: 99 }], 1440, 900)
    expect(placed[1].y).toBe(400)
    expect(placed[0].y).not.toBe(400)
  })
})
