import asyncio
import unittest

from src.working import (
    QUEUED_NOTE,
    remove_note,
    send_queued_note,
    start_typing,
    stop_typing,
    topic_thread_id,
)


class FakeChat:
    def __init__(self, fail=False):
        self.actions = []
        self.kwargs = []
        self.fail = fail

    async def send_action(self, action, **kwargs):
        if self.fail:
            raise RuntimeError("flood")
        self.actions.append(action)
        self.kwargs.append(kwargs)


class FakeNote:
    def __init__(self, fail=False):
        self.deleted = False
        self.fail = fail

    async def delete(self):
        if self.fail:
            raise RuntimeError("gone")
        self.deleted = True


class FakeMessage:
    def __init__(self, chat=None, note=None, thread_id=None, is_topic=False):
        self.chat = chat or FakeChat()
        self.note = note or FakeNote()
        self.sent = []
        self.message_thread_id = thread_id
        self.is_topic_message = is_topic

    async def reply_text(self, text):
        self.sent.append(text)
        return self.note


class TestWorkingSignal(unittest.IsolatedAsyncioTestCase):
    async def test_typing_is_sent_immediately_and_refreshed(self):
        msg = FakeMessage()
        task = start_typing(msg, refresh_s=0.02)
        await asyncio.sleep(0.09)
        await stop_typing(task)
        self.assertGreaterEqual(len(msg.chat.actions), 3)
        self.assertEqual(set(msg.chat.actions), {"typing"})
        count = len(msg.chat.actions)
        await asyncio.sleep(0.06)
        self.assertEqual(len(msg.chat.actions), count)  # stopped for good

    async def test_typing_goes_to_the_topic(self):
        msg = FakeMessage(thread_id=77, is_topic=True)
        task = start_typing(msg, refresh_s=0.02)
        await asyncio.sleep(0.05)
        await stop_typing(task)
        self.assertTrue(msg.chat.kwargs)
        self.assertTrue(all(k == {"message_thread_id": 77} for k in msg.chat.kwargs))

    async def test_typing_without_topic_has_no_thread_id(self):
        # Plain reply threads carry a thread id but are not topics: sending it
        # to a chat without topics would be rejected by Telegram.
        for thread_id, is_topic in ((None, False), (77, False)):
            msg = FakeMessage(thread_id=thread_id, is_topic=is_topic)
            task = start_typing(msg, refresh_s=0.02)
            await asyncio.sleep(0.05)
            await stop_typing(task)
            self.assertTrue(msg.chat.kwargs)
            self.assertTrue(all(k == {} for k in msg.chat.kwargs))

    async def test_topic_thread_id(self):
        self.assertEqual(topic_thread_id(FakeMessage(thread_id=77, is_topic=True)), 77)
        self.assertIsNone(topic_thread_id(FakeMessage(thread_id=77, is_topic=False)))
        self.assertIsNone(topic_thread_id(FakeMessage(thread_id=None, is_topic=True)))
        self.assertIsNone(topic_thread_id(object()))  # no thread attributes at all

    async def test_typing_errors_never_escape(self):
        msg = FakeMessage(chat=FakeChat(fail=True))
        task = start_typing(msg, refresh_s=0.01)
        await asyncio.sleep(0.04)
        await stop_typing(task)  # must not raise

    async def test_stop_typing_accepts_none(self):
        await stop_typing(None)

    async def test_queued_note_only_when_busy(self):
        msg = FakeMessage()
        self.assertIsNone(await send_queued_note(msg, busy=False))
        self.assertEqual(msg.sent, [])
        note = await send_queued_note(msg, busy=True)
        self.assertEqual(msg.sent, [QUEUED_NOTE])
        self.assertIs(note, msg.note)

    async def test_note_send_failure_is_swallowed(self):
        class Broken:
            async def reply_text(self, text):
                raise RuntimeError("blocked")

        self.assertIsNone(await send_queued_note(Broken(), busy=True))

    async def test_remove_note(self):
        note = FakeNote()
        await remove_note(note)
        self.assertTrue(note.deleted)
        await remove_note(None)
        await remove_note(FakeNote(fail=True))  # must not raise


if __name__ == "__main__":
    unittest.main()
