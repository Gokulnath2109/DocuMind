import { useState } from 'react';

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="md-codeblock">
      <div className="md-codeblock__header">
        <span className="md-codeblock__lang">{language || 'text'}</span>
        <button
          type="button"
          className="btn btn--ghost btn--xs"
          onClick={handleCopy}
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="md-codeblock__pre">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function isSafeHttpUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

function renderInline(text, sources, onOpenCitation, keyPrefix) {
  if (!text) return null;
  const sourceMap = new Map(
    (sources || []).map((s) => [Number(s.source_number), s])
  );
  // Tokenize inline code, links, bold, italic, and [Source N]
  const tokenRegex =
    /(`[^`]+`)|(\[[^\]]+\]\([^)]+\))|(\*\*[^*]+\*\*)|(\*[^*]+\*)|(\[Source\s+\d+\])/gi;
  const nodes = [];
  let lastIdx = 0;
  let match;
  let tokenIdx = 0;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${tokenIdx++}`;

    if (match[1]) {
      nodes.push(
        <code key={key} className="md-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (match[2]) {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (linkMatch && isSafeHttpUrl(linkMatch[2].trim())) {
        nodes.push(
          <a
            key={key}
            href={linkMatch[2].trim()}
            target="_blank"
            rel="noopener noreferrer"
            className="md-link"
          >
            {linkMatch[1]}
          </a>
        );
      } else {
        nodes.push(token);
      }
    } else if (match[3]) {
      nodes.push(
        <strong key={key}>
          {renderInline(token.slice(2, -2), sources, onOpenCitation, `${key}-b`)}
        </strong>
      );
    } else if (match[4]) {
      nodes.push(
        <em key={key}>
          {renderInline(token.slice(1, -1), sources, onOpenCitation, `${key}-i`)}
        </em>
      );
    } else if (match[5]) {
      const numMatch = token.match(/^\[Source\s+(\d+)\]$/i);
      const src = numMatch ? sourceMap.get(Number(numMatch[1])) : null;
      if (src && onOpenCitation) {
        nodes.push(
          <button
            key={key}
            type="button"
            className="chat-inline-cite chat-inline-cite--btn"
            onClick={() => onOpenCitation(src)}
          >
            {token}
          </button>
        );
      } else {
        nodes.push(token);
      }
    }
    lastIdx = tokenRegex.lastIndex;
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }
  return nodes;
}

function splitBlocks(markdown) {
  const lines = String(markdown || '').replace(/\r\n/g, '\n').split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block (handles unclosed blocks gracefully during streaming)
    const fenceMatch = line.match(/^```([\w+-]*)\s*$/);
    if (fenceMatch) {
      const lang = fenceMatch[1] || 'text';
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].match(/^```\s*$/)) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].match(/^```\s*$/)) {
        i += 1;
      }
      blocks.push({ type: 'code', language: lang, code: codeLines.join('\n') });
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      blocks.push({
        type: 'heading',
        level: headingMatch[1].length,
        text: headingMatch[2],
      });
      i += 1;
      continue;
    }

    // Blockquote
    if (line.trimStart().startsWith('>')) {
      const quoteLines = [];
      while (i < lines.length && lines[i].trimStart().startsWith('>')) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i += 1;
      }
      blocks.push({ type: 'blockquote', text: quoteLines.join(' ') });
      continue;
    }

    // Table
    if (
      line.includes('|') &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const parseRow = (r) =>
        r
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => c.trim());
      const headers = parseRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        rows.push(parseRow(lines[i]));
        i += 1;
      }
      blocks.push({ type: 'table', headers, rows });
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ''));
        i += 1;
      }
      blocks.push({ type: 'ul', items });
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push({ type: 'ol', items });
      continue;
    }

    // Paragraph
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].match(/^```/) &&
      !lines[i].match(/^#{1,3}\s+/) &&
      !lines[i].trimStart().startsWith('>') &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    blocks.push({ type: 'paragraph', text: paraLines.join(' ') });
  }

  return blocks;
}

export function MarkdownRenderer({ content, sources, onOpenCitation }) {
  const blocks = splitBlocks(content);

  return (
    <div className="md-body">
      {blocks.map((block, idx) => {
        const key = `blk-${idx}`;
        if (block.type === 'code') {
          return (
            <CodeBlock
              key={key}
              language={block.language}
              code={block.code}
            />
          );
        }
        if (block.type === 'heading') {
          const Tag = `h${Math.min(block.level + 2, 5)}`;
          return (
            <Tag key={key} className="md-heading">
              {renderInline(block.text, sources, onOpenCitation, key)}
            </Tag>
          );
        }
        if (block.type === 'blockquote') {
          return (
            <blockquote key={key} className="md-blockquote">
              {renderInline(block.text, sources, onOpenCitation, key)}
            </blockquote>
          );
        }
        if (block.type === 'table') {
          return (
            <div key={key} className="md-table-wrap">
              <table className="md-table">
                <thead>
                  <tr>
                    {block.headers.map((h, hIdx) => (
                      <th key={`${key}-h-${hIdx}`}>
                        {renderInline(h, sources, onOpenCitation, `${key}-h-${hIdx}`)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, rIdx) => (
                    <tr key={`${key}-r-${rIdx}`}>
                      {row.map((cell, cIdx) => (
                        <td key={`${key}-c-${rIdx}-${cIdx}`}>
                          {renderInline(
                            cell,
                            sources,
                            onOpenCitation,
                            `${key}-c-${rIdx}-${cIdx}`
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        if (block.type === 'ul') {
          return (
            <ul key={key} className="md-list">
              {block.items.map((item, iIdx) => (
                <li key={`${key}-li-${iIdx}`}>
                  {renderInline(item, sources, onOpenCitation, `${key}-li-${iIdx}`)}
                </li>
              ))}
            </ul>
          );
        }
        if (block.type === 'ol') {
          return (
            <ol key={key} className="md-list">
              {block.items.map((item, iIdx) => (
                <li key={`${key}-ol-${iIdx}`}>
                  {renderInline(item, sources, onOpenCitation, `${key}-ol-${iIdx}`)}
                </li>
              ))}
            </ol>
          );
        }
        return (
          <p key={key} className="md-paragraph">
            {renderInline(block.text, sources, onOpenCitation, key)}
          </p>
        );
      })}
    </div>
  );
}
