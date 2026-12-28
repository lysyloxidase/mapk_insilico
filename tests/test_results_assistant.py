import csv
import importlib.util
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import results_assistant as assistant


class ResultsAssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = assistant.load_results()
        cls.cases = json.loads((assistant.ROOT/'evaluation/results_questions.json').read_text(encoding='utf-8'))
        cls.case = next(case for case in cls.cases if case['id'] == 'sequential_contrast_en')
        cls.query = assistant.parse_plan(cls.case['plan'])[0]

    def test_reference_set_resolves(self):
        self.assertTrue(all(case['passed'] for case in assistant.evaluate(self.cases, self.index)))

    def test_citations_point_to_original_rows(self):
        result = assistant.compare(self.query, self.index)
        for field in ('reference', 'alternative'):
            value = result[f'{field}_result']
            path, line = value['source'].rsplit(':', 1)
            with (assistant.ROOT/path).open(newline='', encoding='utf-8') as source:
                row = list(csv.DictReader(source))[int(line)-2]
            self.assertEqual(row['features'], getattr(self.query, field))
            self.assertEqual(float(row['pooled_rmse']), value['rmse'])
        self.assertAlmostEqual(result['rmse_reduction_percent'], -3.9134, places=3)

    def test_rejects_mismatched_filters_and_arbitrary_paths(self):
        for bad in (replace(self.query, noise=.2), replace(self.query, dataset='../README.md'),
                    replace(self.query, scope='matched'), replace(self.query, alternative=self.query.reference)):
            with self.subTest(query=bad), self.assertRaises(assistant.QueryError):
                assistant.compare(bad, self.index)

    def test_rejects_extra_fields_and_wrong_types(self):
        query = self.case['plan']['queries'][0]
        for data in ({**query, 'source': 'README.md'}, {**query, 'noise': True},
                     {**query, 'noise': float('nan')}, {**query, 'alternative': ['history3']}):
            with self.subTest(data=data), self.assertRaises(assistant.QueryError):
                assistant.parse_plan({'status': 'supported', 'queries': [data]})

    def test_plan_cannot_be_empty_or_repeat_comparisons(self):
        query = self.case['plan']['queries'][0]
        for status, rows in (('supported', []), ('unsupported', [query]),
                             ('supported', [query, query]), ('supported', [query]*5)):
            with self.subTest(status=status, rows=len(rows)), self.assertRaises(assistant.QueryError):
                assistant.parse_plan({'status': status, 'queries': rows})

    def test_structured_tool_and_unsupported_question(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(status='completed', output=[SimpleNamespace(
            type='function_call', name=assistant.TOOL_NAME,
            arguments=json.dumps({'status': 'unsupported', 'queries': []}))])
        self.assertEqual(assistant.route_question(client, 'mock-model', 'Pytanie bez danych', self.index), [])
        request = client.responses.create.call_args.kwargs
        self.assertTrue(request['tools'][0]['strict'])
        self.assertFalse(request['parallel_tool_calls'])
        self.assertFalse(request['store'])
        self.assertEqual(request['tool_choice']['name'], assistant.TOOL_NAME)

    def test_wrong_tool_and_incomplete_api_response_are_rejected(self):
        client = Mock()
        for response in (
            SimpleNamespace(status='incomplete', output=[]),
            SimpleNamespace(status='completed', output=[]),
            SimpleNamespace(status='completed', output=[SimpleNamespace(type='function_call', name='read_file')]),
        ):
            with self.subTest(response=response), self.assertRaises(assistant.QueryError):
                client.responses.create.return_value = response
                assistant.route_question(client, 'mock-model', self.case['question'], self.index)

    def test_schema_valid_but_missing_result_is_rejected(self):
        client = Mock()
        # matched exists in stage 5 and in the schema, but not in stage 6.
        bad_query = {**self.case['plan']['queries'][0], 'scope': 'matched'}
        client.responses.create.return_value = SimpleNamespace(status='completed', output=[SimpleNamespace(
            type='function_call', name=assistant.TOOL_NAME,
            arguments=json.dumps({'status': 'supported', 'queries': [bad_query]}))])
        with self.assertRaises(assistant.QueryError):
            assistant.route_question(client, 'mock-model', self.case['question'], self.index)

    def test_evaluation_detects_wrong_baseline(self):
        result = assistant.evaluate([self.case], self.index, lambda _: [replace(self.query, reference='protocol_free')])
        self.assertFalse(result[0]['passed'])

    @unittest.skipUnless(importlib.util.find_spec('openai'), 'optional OpenAI SDK unavailable')
    def test_sdk_round_trip_with_mock_http_transport(self):
        import httpx
        from openai import OpenAI

        def respond(request):
            self.assertEqual(request.url.path, '/v1/responses')
            body = json.loads(request.content)
            self.assertEqual(body['tools'][0]['type'], 'function')
            self.assertEqual(body['input'], self.case['question'])
            self.assertNotIn('0.008313713723098177', json.dumps(body))
            return httpx.Response(200, json={
                'id': 'resp_test', 'object': 'response', 'created_at': 0, 'status': 'completed',
                'model': 'mock-model', 'output': [{
                    'type': 'function_call', 'id': 'fc_test', 'call_id': 'call_test',
                    'name': assistant.TOOL_NAME, 'arguments': json.dumps(self.case['plan']),
                }],
            })

        with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
            client = OpenAI(api_key='test-only', base_url='https://mock.invalid/v1', http_client=http_client)
            actual = assistant.route_question(client, 'mock-model', self.case['question'], self.index)
        self.assertEqual(actual, [self.query])


if __name__ == '__main__':
    unittest.main()
