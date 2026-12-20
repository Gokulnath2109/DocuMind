import { useCallback, useEffect, useRef, useState } from 'react';
import { conversationService } from '../services/conversationService';

export function useConversations() {
  const [conversations, setConversations] = useState([]);
  const [activeConversation, setActiveConversation] = useState(null);
  const [messages, setMessages] = useState([]);
  const [listLoading, setListLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [sending, setSending] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [draftsByConversationId, setDraftsByConversationId] = useState({});
  const [error, setError] = useState(null);

  const abortControllerRef = useRef(null);
  const activeConversationIdRef = useRef(null);
  const deletingIdsRef = useRef(new Set());

  const activeDraftKey = activeConversation?.conversation_id || '__new__';
  const currentDraft = draftsByConversationId[activeDraftKey] || '';

  const setDraft = useCallback(
    (value) => {
      const key = activeConversationIdRef.current || '__new__';
      setDraftsByConversationId((prev) => ({ ...prev, [key]: value }));
    },
    []
  );

  useEffect(() => {
    activeConversationIdRef.current = activeConversation?.conversation_id || null;
  }, [activeConversation]);

  const stopGeneration = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      stopGeneration();
    };
  }, [stopGeneration]);

  const refreshConversations = useCallback(async () => {
    setListLoading(true);
    try {
      const data = await conversationService.listConversations();
      setConversations(data.conversations || []);
      setError(null);
    } catch (err) {
      setError(err.message || 'Failed to load conversations.');
    } finally {
      setListLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations]);

  const selectConversation = useCallback(async (conversationId) => {
    if (!conversationId) return;
    stopGeneration();
    setDetailLoading(true);
    setError(null);
    try {
      const detail = await conversationService.getConversation(conversationId);
      setActiveConversation(detail.conversation);
      setMessages(detail.messages || []);
    } catch (err) {
      setError(err.message || 'Failed to open conversation.');
    } finally {
      setDetailLoading(false);
    }
  }, [stopGeneration]);

  const createConversation = useCallback(async (title = null) => {
    stopGeneration();
    setError(null);
    try {
      const created = await conversationService.createConversation(title);
      setConversations((prev) => [created, ...prev]);
      setActiveConversation(created);
      setMessages([]);
      return created;
    } catch (err) {
      setError(err.message || 'Failed to create conversation.');
      return null;
    }
  }, [stopGeneration]);

  const renameConversation = useCallback(async (conversationId, newTitle) => {
    const trimmed = newTitle.trim();
    if (!trimmed) return false;
    setError(null);
    try {
      const updated = await conversationService.renameConversation(
        conversationId,
        trimmed
      );
      setConversations((prev) =>
        prev.map((c) => (c.conversation_id === conversationId ? updated : c))
      );
      setActiveConversation((prev) =>
        prev?.conversation_id === conversationId ? updated : prev
      );
      return true;
    } catch (err) {
      setError(err.message || 'Failed to rename conversation.');
      return false;
    }
  }, []);

  const deleteConversation = useCallback(
    async (conversationId) => {
      if (!conversationId || deletingIdsRef.current.has(conversationId)) {
        return false;
      }
      deletingIdsRef.current.add(conversationId);
      setDeletingId(conversationId);
      setError(null);

      const wasActive = activeConversationIdRef.current === conversationId;
      if (wasActive) {
        stopGeneration();
      }

      const reconcileDeleted = async () => {
        setDraftsByConversationId((prev) => {
          if (!(conversationId in prev)) return prev;
          const next = { ...prev };
          delete next[conversationId];
          return next;
        });
        const remaining = conversations.filter(
          (c) => c.conversation_id !== conversationId
        );
        setConversations(remaining);
        if (wasActive) {
          if (remaining.length > 0) {
            await selectConversation(remaining[0].conversation_id);
          } else {
            setActiveConversation(null);
            setMessages([]);
          }
        }
      };

      try {
        await conversationService.deleteConversation(conversationId);
        await reconcileDeleted();
        return true;
      } catch (err) {
        if (err.status === 404) {
          // Conversation was already deleted on the server; reconcile stale UI state.
          await reconcileDeleted();
          await refreshConversations();
          return true;
        }
        setError(err.message || 'Failed to delete conversation.');
        return false;
      } finally {
        deletingIdsRef.current.delete(conversationId);
        setDeletingId((prev) => (prev === conversationId ? null : prev));
      }
    },
    [conversations, refreshConversations, selectConversation, stopGeneration]
  );

  const clearMessages = useCallback(async (conversationId) => {
    setError(null);
    try {
      const updated = await conversationService.clearMessages(conversationId);
      setMessages([]);
      setActiveConversation(updated);
      setConversations((prev) =>
        prev.map((c) => (c.conversation_id === conversationId ? updated : c))
      );
      return true;
    } catch (err) {
      setError(err.message || 'Failed to clear messages.');
      return false;
    }
  }, []);

  const sendMessage = useCallback(
    async (question, options = {}) => {
      const trimmed = question.trim();
      if (!trimmed || sending) return false;

      setSending(true);
      setError(null);
      const controller = new AbortController();
      abortControllerRef.current = controller;

      const tempUserId = `temp-user-${Date.now()}`;
      const tempAssistantId = `temp-assistant-${Date.now()}`;
      const initialDraftKey = activeConversation?.conversation_id || '__new__';
      let targetConvoId = activeConversation?.conversation_id || null;

      try {
        let targetConvo = activeConversation;
        if (!targetConvo) {
          targetConvo = await conversationService.createConversation();
          targetConvoId = targetConvo.conversation_id;
          activeConversationIdRef.current = targetConvoId;
          setConversations((prev) => [targetConvo, ...prev]);
          setActiveConversation(targetConvo);
        }

        // Clear the originating conversation's draft immediately on send.
        setDraftsByConversationId((prev) => ({
          ...prev,
          [initialDraftKey]: '',
          [targetConvoId]: '',
        }));

        const nowIso = new Date().toISOString();
        setMessages((prev) => [
          ...prev,
          {
            message_id: tempUserId,
            conversation_id: targetConvoId,
            role: 'user',
            content: trimmed,
            created_at: nowIso,
          },
          {
            message_id: tempAssistantId,
            conversation_id: targetConvoId,
            role: 'assistant',
            content: '',
            created_at: nowIso,
            sources: [],
            isStreaming: true,
          },
        ]);

        let streamCompleted = false;
        let streamErrorMsg = null;

        await conversationService.streamMessage(
          targetConvoId,
          { question: trimmed, ...options },
          {
            signal: controller.signal,
            onEvent: (eventName, data) => {
              if (activeConversationIdRef.current !== targetConvoId) return;

              if (eventName === 'start') {
                setMessages((prev) =>
                  prev.map((m) => {
                    if (m.message_id === tempUserId && data.rewritten_query) {
                      return { ...m, rewritten_query: data.rewritten_query };
                    }
                    if (m.message_id === tempAssistantId) {
                      return {
                        ...m,
                        sources: data.sources || [],
                        provider: data.provider || null,
                        model: data.model || null,
                      };
                    }
                    return m;
                  })
                );
              } else if (eventName === 'chunk') {
                const delta = data?.delta || '';
                if (!delta) return;
                setMessages((prev) =>
                  prev.map((m) =>
                    m.message_id === tempAssistantId
                      ? { ...m, content: `${m.content}${delta}` }
                      : m
                  )
                );
              } else if (eventName === 'complete') {
                streamCompleted = true;
                setActiveConversation(data.conversation);
                setConversations((prev) => {
                  const without = prev.filter(
                    (c) =>
                      c.conversation_id !== data.conversation.conversation_id
                  );
                  return [data.conversation, ...without];
                });
                setMessages((prev) => {
                  const withoutTemp = prev.filter(
                    (m) =>
                      m.message_id !== tempUserId &&
                      m.message_id !== tempAssistantId
                  );
                  return [
                    ...withoutTemp,
                    data.user_message,
                    data.assistant_message,
                  ];
                });
              } else if (eventName === 'error') {
                streamErrorMsg =
                  data?.message || 'Failed to generate streaming response.';
              }
            },
          }
        );

        if (streamErrorMsg) {
          throw new Error(streamErrorMsg);
        }
        if (!streamCompleted && !controller.signal.aborted) {
          throw new Error('Response stream ended unexpectedly before completion.');
        }
        return true;
      } catch (err) {
        if (err.name === 'AbortError') {
          if (activeConversationIdRef.current === targetConvoId) {
            setMessages((prev) =>
              prev
                .map((m) =>
                  m.message_id === tempAssistantId
                    ? m.content
                      ? { ...m, isStreaming: false, isStopped: true }
                      : null
                    : m
                )
                .filter(Boolean)
            );
          }
          return false;
        }
        if (activeConversationIdRef.current === targetConvoId) {
          setMessages((prev) =>
            prev.filter(
              (m) =>
                m.message_id !== tempUserId && m.message_id !== tempAssistantId
            )
          );
        }
        const restoreKey = targetConvoId || initialDraftKey;
        setDraftsByConversationId((prev) => {
          if (prev[restoreKey]) return prev;
          return { ...prev, [restoreKey]: question };
        });
        setError(err.message || 'Failed to generate response.');
        return false;
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setSending(false);
      }
    },
    [activeConversation, sending]
  );

  return {
    conversations,
    activeConversation,
    messages,
    listLoading,
    detailLoading,
    sending,
    deletingId,
    currentDraft,
    setDraft,
    error,
    refreshConversations,
    selectConversation,
    createConversation,
    renameConversation,
    deleteConversation,
    clearMessages,
    sendMessage,
    stopGeneration,
  };
}
