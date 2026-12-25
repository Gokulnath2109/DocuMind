import { expect, test } from '@playwright/test';

/**
 * Build a minimal valid 2-page PDF containing searchable text on both pages.
 * Page 1: introductory filler; Page 2: Python variable definition for #page=2 navigation.
 */
function buildTwoPagePdfBuffer() {
  const objects = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n',
    '4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n',
    '5 0 obj\n<< /Length 73 >>\nstream\nBT /F1 12 Tf 72 720 Td (Chapter 1 Introduction to Programming Concepts) Tj ET\nendstream\nendobj\n',
    '6 0 obj\n<< /Length 96 >>\nstream\nBT /F1 12 Tf 72 720 Td (In Python, a variable is a name that refers to a value and binds objects.) Tj ET\nendstream\nendobj\n',
    '7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n',
  ];

  let pdf = '%PDF-1.4\n';
  const offsets = [0];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(pdf, 'utf8'));
    pdf += obj;
  }
  const xrefOffset = Buffer.byteLength(pdf, 'utf8');
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += '0000000000 65535 f \n';
  for (let i = 1; i <= objects.length; i += 1) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  return Buffer.from(pdf, 'utf8');
}

async function registerAndLogin(page, email, password = 'StrongPassword123') {
  await page.goto('/');
  await page.getByRole('button', { name: 'Create Account' }).click();
  await page.getByPlaceholder('Alice Johnson').fill('E2E User');
  await page.getByPlaceholder('alice@example.com').fill(email);
  await page.getByPlaceholder('At least 8 characters').fill(password);
  await page.getByPlaceholder('Re-enter your password').fill(password);
  await page.locator('form button[type="submit"]').click();

  await expect(page.getByText('Account created successfully')).toBeVisible();
  await page.getByRole('button', { name: 'Sign In' }).first().click();
  await page.getByPlaceholder('alice@example.com').fill(email);
  await page.getByPlaceholder('At least 8 characters').fill(password);
  await page.locator('form button[type="submit"]').click();

  await expect(page.getByRole('navigation', { name: 'Primary Navigation' }).or(page.locator('aside[aria-label="Primary Navigation"]'))).toBeVisible();
}

test.describe('DocuMind Automated Browser E2E', () => {
  test('1-4. Registration, invalid login error, valid login, and session persistence across refresh', async ({ page }) => {
    const email = `auth_${Date.now()}@example.com`;
    const password = 'StrongPassword123';

    // 1. Registration
    await page.goto('/');
    await page.getByRole('button', { name: 'Create Account' }).click();
    await page.getByPlaceholder('Alice Johnson').fill('Auth Tester');
    await page.getByPlaceholder('alice@example.com').fill(email);
    await page.getByPlaceholder('At least 8 characters').fill(password);
    await page.getByPlaceholder('Re-enter your password').fill(password);
    await page.locator('form button[type="submit"]').click();
    await expect(page.getByText('Account created successfully')).toBeVisible();

    // 4. Invalid login error
    await page.getByRole('button', { name: 'Sign In' }).first().click();
    await page.getByPlaceholder('alice@example.com').fill(email);
    await page.getByPlaceholder('At least 8 characters').fill('WrongPassword999');
    await page.locator('form button[type="submit"]').click();
    await expect(page.locator('.chat-error').first()).toBeVisible();

    // 2. Valid login
    await page.getByPlaceholder('At least 8 characters').fill(password);
    await page.locator('form button[type="submit"]').click();
    await expect(page.locator('aside[aria-label="Primary Navigation"]')).toBeVisible();

    // 3. Session persistence after refresh
    await page.reload();
    await expect(page.locator('aside[aria-label="Primary Navigation"]')).toBeVisible();
    await expect(page.getByText('Auth Tester')).toBeVisible();
  });

  test('5-8. Document upload, upload cancellation, listing, and deletion', async ({ page }) => {
    const email = `docs_${Date.now()}@example.com`;
    await registerAndLogin(page, email);

    await page.locator('aside[aria-label="Primary Navigation"]').getByRole('button', { name: /Documents/i }).click();
    await expect(page.locator('section[aria-label="Upload Document"]')).toBeVisible();

    // 6. Upload cancellation (controlled delay so Cancel Upload button is reliably clickable)
    let delayedOnce = false;
    await page.route('**/api/documents/upload?*', async (route) => {
      if (!delayedOnce && route.request().method() === 'POST') {
        delayedOnce = true;
        await new Promise((r) => setTimeout(r, 1500));
        await route.abort();
        return;
      }
      await route.continue();
    });

    await page.locator('input[aria-label="Select document file"]').setInputFiles({
      name: 'cancel_me.pdf',
      mimeType: 'application/pdf',
      buffer: buildTwoPagePdfBuffer(),
    });
    const cancelBtn = page.getByRole('button', { name: 'Cancel Upload' });
    await expect(cancelBtn).toBeVisible();
    await cancelBtn.click();
    await expect(page.getByText(/cancelled/i)).toBeVisible();
    await page.unroute('**/api/documents/upload?*');

    // 5 & 7. Document upload & listing
    await page.locator('input[aria-label="Select document file"]').setInputFiles({
      name: 'e2e_python.pdf',
      mimeType: 'application/pdf',
      buffer: buildTwoPagePdfBuffer(),
    });
    const docRow = page.locator('tr', { hasText: 'e2e_python.pdf' });
    await expect(docRow).toBeVisible();
    await expect(docRow.getByText(/Indexed/i)).toBeVisible({ timeout: 20_000 });

    // 8. Document deletion with confirmation
    await docRow.getByRole('button', { name: 'Delete' }).click();
    await docRow.getByRole('button', { name: 'Confirm' }).click();
    await expect(docRow).toHaveCount(0);
  });

  test('9-15. Chat SSE streaming, warnings, citations, PDF page navigation, and abstention', async ({ page }) => {
    const email = `chat_${Date.now()}@example.com`;
    await registerAndLogin(page, email);

    // Upload and index test PDF
    await page.locator('aside[aria-label="Primary Navigation"]').getByRole('button', { name: /Documents/i }).click();
    await page.locator('input[aria-label="Select document file"]').setInputFiles({
      name: 'python_guide.pdf',
      mimeType: 'application/pdf',
      buffer: buildTwoPagePdfBuffer(),
    });
    const docRow = page.locator('tr', { hasText: 'python_guide.pdf' });
    await expect(docRow.getByText(/Indexed/i)).toBeVisible({ timeout: 20_000 });

    // Navigate to AI Chat
    await page.locator('aside[aria-label="Primary Navigation"]').getByRole('button', { name: /AI Chat/i }).click();
    const input = page.getByPlaceholder('Ask a question (Enter to send, Shift+Enter for newline)...');
    await expect(input).toBeVisible();

    // 9, 10, 13, 14. Chat submission, SSE streaming, citation rendering, and PDF page navigation
    await page.evaluate(() => {
      const origOpen = window.open;
      window.__openedPdfUrls = [];
      window.open = function (url, ...rest) {
        window.__openedPdfUrls.push(String(url));
        return origOpen.call(this, url, ...rest);
      };
    });

    await input.fill('What is a variable in Python?');
    await page.getByRole('button', { name: 'Send' }).click();

    await expect(
      page.locator('.chat-message__content .md-paragraph', {
        hasText: /In Python, a variable is a name that refers to a value/i,
      }).first()
    ).toBeVisible();
    const inlineCite = page.locator('.chat-inline-cite--btn', { hasText: '[Source 1]' }).first();
    await expect(inlineCite).toBeVisible();

    const pdfFetchPromise = page.waitForResponse(
      (r) => r.url().includes('/api/documents/') && r.url().endsWith('/file') && r.status() === 200
    );
    await inlineCite.click();
    await pdfFetchPromise;
    await expect
      .poll(async () => page.evaluate(() => window.__openedPdfUrls))
      .toEqual([expect.stringMatching(/\/api\/documents\/.*\/file#page=2$/)]);

    // 11. Partial-context warning display
    await input.fill('What are the partial benchmark details for Python variables?');
    await page.getByRole('button', { name: 'Send' }).click();
    await expect(page.getByText(/Partial context: Answer is limited to facts found in your documents/i)).toBeVisible();

    // 12. Truncation warning display
    await input.fill('Please truncate this answer about Python variables');
    await page.getByRole('button', { name: 'Send' }).click();
    await expect(page.getByText(/Generation was truncated/i)).toBeVisible();

    // 15. Out-of-scope question and abstention
    await input.fill('Who won the 1998 World Cup on Mars?');
    await page.getByRole('button', { name: 'Send' }).click();
    await expect(page.getByText(/Insufficient context in retrieved documents/i)).toBeVisible();
  });
});
