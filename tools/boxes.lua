-- ::: pitfall / note / milestone / source  ->  coloured boxes in LaTeX, styled divs in HTML
local titles = { pitfall = "Watch out", note = "In production", milestone = "Milestone" }
function Div(el)
  local kind = el.classes[1]
  if kind == "source" then
    if FORMAT:match("latex") then
      return { pandoc.RawBlock("latex", "\\begin{srcline}"), el, pandoc.RawBlock("latex", "\\end{srcline}") }
    end
    return el
  end
  if not titles[kind] then return nil end
  local title = el.attributes.title or titles[kind]
  if FORMAT:match("latex") then
    local out = { pandoc.RawBlock("latex", "\\begin{" .. kind .. "box}{" .. title .. "}") }
    for _, b in ipairs(el.content) do out[#out + 1] = b end
    out[#out + 1] = pandoc.RawBlock("latex", "\\end{" .. kind .. "box}")
    return out
  end
  table.insert(el.content, 1, pandoc.Para({ pandoc.Strong(title) }))
  return el
end
function CodeBlock(el)
  if FORMAT:match("latex") and el.classes[1] == "output" then
    local text = el.text:gsub("\\", "\1"):gsub("([{}])", "\\%1"):gsub("\1", "\\textbackslash{}")
    return pandoc.RawBlock("latex", "\\begin{outputbox}\\small\\begin{alltt}" .. text .. "\\end{alltt}\\end{outputbox}")
  end
end

-- Keep short code blocks whole, and keep code together with the output it printed.
function Blocks(blocks)
  if not FORMAT:match("latex") then return nil end
  local out = {}
  for i, b in ipairs(blocks) do
    if b.t == "CodeBlock" and b.classes[1] ~= "output" then
      local _, n = b.text:gsub("\n", "")
      local nxt = blocks[i + 1]
      if nxt and nxt.t == "CodeBlock" and nxt.classes[1] == "output" then
        local _, m = nxt.text:gsub("\n", "")
        n = n + m + 4
      end
      if n <= 24 then
        out[#out + 1] = pandoc.RawBlock("latex", "\\needspace{" .. (n + 4) * 13 .. "pt}")
      end
    end
    local below = blocks[i + 1]
    if b.t == "Header" and below and below.t == "Table" then  -- a heading stays with its table
      local rows = 0
      for _, body in ipairs(below.bodies) do rows = rows + #body.body end
      if rows <= 10 then
        out[#out + 1] = pandoc.RawBlock("latex", "\\needspace{" .. (rows + 3) * 18 + 60 .. "pt}")
      end
    end
    if b.t == "Table" then  -- short tables stay on one page
      local rows = 0
      for _, body in ipairs(b.bodies) do rows = rows + #body.body end
      if rows <= 10 then
        out[#out + 1] = pandoc.RawBlock("latex", "\\needspace{" .. (rows + 3) * 18 .. "pt}")
      end
    end
    out[#out + 1] = b
  end
  return out
end
return { { Blocks = Blocks }, { Div = Div, CodeBlock = CodeBlock } }
