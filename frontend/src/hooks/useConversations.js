import { useCallback, useEffect, useState } from 'react';
import { conversationService } from '../services/conversationService';

export function useConversations() {
  const [conversations, setConversations] = useState([]);
  const [activeConversation, setActiveConversation] = useState(null);
  const [messages, setMessages] = useState([]);
  const [listLoading, setListLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);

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
  }, []);

  const createConversation = useCallback(async (title = null) => {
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
  }, []);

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
      setError(null);
      try {
        await conversationService.deleteConversation(conversationId);
        setConversations((prev) =>
          prev.filter((c) => c.conversation_id !== conversationId)
        );
        if (activeConversation?.conversation_id === conversationId) {
          setActiveConversation(null);
          setMessages([]);
        }
        return true;
      } catch (err) {
        setError(err.message || 'Failed to delete conversation.');
        return false;
      }
    },
    [activeConversation]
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
      if (!trimmed) return false;
      setSending(true);
      setError(null);
      try {
        let targetConvo = activeConversation;
        if (!targetConvo) {
          targetConvo = await conversationService.createConversation();
          setConversations((prev) => [targetConvo, ...prev]);
          setActiveConversation(targetConvo);
        }

        const turn = await conversationService.sendMessage(
          targetConvo.conversation_id,
          {
            question: trimmed,
            ...options,
          }
        );

        setActiveConversation(turn.conversation);
        setConversations((prev) => {
          const without = prev.filter(
            (c) => c.conversation_id !== turn.conversation.conversation_id
          );
          return [turn.conversation, ...without];
        });
        setMessages((prev) => [
          ...prev,
          turn.user_message,
          turn.assistant_message,
        ]);
        return true;
      } catch (err) {
        setError(err.message || 'Failed to generate response.');
        return false;
      } finally {
        setSending(false);
      }
    },
    [activeConversation]
  );

  return {
    conversations,
    activeConversation,
    messages,
    listLoading,
    detailLoading,
    sending,
    error,
    refreshConversations,
    selectConversation,
    createConversation,
    renameConversation,
    deleteConversation,
    clearMessages,
    sendMessage,
  };
}
