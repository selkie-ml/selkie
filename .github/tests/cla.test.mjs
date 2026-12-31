import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const workflow = readFileSync(new URL('../workflows/cla.yml', import.meta.url), 'utf8')
const script = workflow.split('script: |\n')[1].replace(/^ {12}/gm, '')
const AsyncFunction = (async () => {}).constructor
const execute = new AsyncFunction('github', 'context', 'process', 'core', 'Date', script)
const phrase = 'I have read the CLA Document and I hereby sign the CLA'
const entityPhrase = name => phrase + ' on behalf of ' + name
const marker = '<!-- selkie-cla-bot -->'
const repo = {owner: 'selkie-ml', repo: 'selkie'}
const url = 'https://github.com/selkie-ml/selkie'
const branch = 'cla-signatures'
const path = 'signatures/cla-v1.json'
const now = '2026-12-30T23:59:59Z'
const earlier = '2026-12-30T23:59:58Z'
const later = '2026-12-31T00:00:00Z'
const at = (created_at, id) => ({created_at, updated_at: created_at, ...(id && {id})})
const promptLine = f => f.comments[0].body.split('\n')[1]
const alice = {id: 1, login: 'alice', type: 'User'}
const bob = {id: 2, login: 'bob', type: 'User'}
const bot = {id: 3, login: 'github-actions[bot]', type: 'Bot'}
const head = 'a'.repeat(40)
const base = 'b'.repeat(40)
const revised = 'c'.repeat(40)
const link = sha => url + '/blob/' + sha + '/CLA.md'
const runUrl = id => url + '/actions/runs/' + id
const encode = bytes => Buffer.from(bytes).toString('base64')
const decode = data => JSON.parse(Buffer.from(data, 'base64').toString())
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')
const blobId = bytes => createHash('sha1').update('blob ' + bytes.length + '\0').update(bytes).digest('hex')
const response = data => ({data})
const conflict = status => Object.assign(Error('GitHub ' + status), {status})
const commit = (author, message = 'A change', sha = head) => ({author, sha, commit: {message}})
const actor = (email, user) => ({email, user: user && {login: user.login, databaseId: user.id}})

function fixture() {
  const pr = {
    number: 7, state: 'open', user: alice, commits: 1,
    base: {ref: 'main', sha: base}, head: {sha: head, repo: {fork: true}}
  }
  const f = {
    clock: earlier, others: [], lists: [], ledgerReads: 0, claReads: 0,
    pr, commits: [commit(alice)], comments: [], statuses: [], updates: 0, reads: 0,
    tip: base, runId: 123, statusCalls: [], warnings: [], baseReads: 0,
    records: null, writes: 0, attempts: 0, conflicts: 0, bootstrap: [], messages: [], actors: [],
    files: new Map([[base, readFileSync(new URL('../../CLA.md', import.meta.url))]])
  }
  const all = () => [f, ...f.others]
  const byNumber = n => all().find(item => item.pr.number === n)
  f.addPR = (ref, sha = head, user = alice, tip = f.tip) => {
    const number = pr.number + f.others.length + 1
    const other = {pr: {...pr, number, base: {ref, sha: tip}, head: {sha}, user},
                   tip, comments: [], commits: [commit(user, 'Change', sha)]}
    f.others.push(other)
    return other
  }
  class Clock extends Date {
    constructor() { super(f.clock) }
  }
  let nextId = 100
  let root
  const git = {
    getRef({ref}) {
      const target = all().find(item => ref === 'heads/' + item.pr.base.ref)
      if (target && ref !== 'heads/' + branch) {
        f.baseReads++
        return response({object: {sha: target.tip}})
      }
      assert.equal(ref, 'heads/' + branch)
      f.ledgerReads++
      if (!f.records) throw conflict(404)
      return response({object: {sha: 'tip'}})
    },
    createBlob({content, encoding}) {
      assert.equal(encoding, 'base64')
      root = decode(content)
      f.bootstrap.push('blob')
      return response({sha: 'blob'})
    },
    createTree({tree}) {
      assert.deepEqual(tree, [{path, mode: '100644', type: 'blob', sha: 'blob'}])
      f.bootstrap.push('tree')
      return response({sha: 'tree'})
    },
    createCommit({tree, parents, message}) {
      assert.equal(tree, 'tree')
      assert.deepEqual(parents, [])
      f.messages.push(message)
      f.bootstrap.push('commit')
      return response({sha: 'root'})
    },
    createRef({ref, sha}) {
      assert.equal(ref, 'refs/heads/' + branch)
      assert.equal(sha, 'root')
      f.bootstrap.push('ref')
      if (f.race) {
        f.records = [f.race]
        throw conflict(422)
      }
      f.records = root
    },
    getBlob({file_sha}) {
      assert.equal(file_sha, 'ledger-' + f.records.length)
      return response({encoding: 'base64', content: encode(JSON.stringify(f.records))})
    }
  }
  const repos = {
    getContent({path: file, ref, headers}) {
      assert.equal(headers.accept, 'application/vnd.github.object+json')
      if (file === 'CLA.md') {
        f.claReads++
        assert.ok(f.files.has(ref))
        const bytes = f.files.get(ref)
        return response({type: 'file', sha: blobId(bytes), encoding: 'base64', content: encode(bytes)})
      }
      assert.equal(file, path)
      assert.equal(ref, 'tip')
      const sha = 'ledger-' + f.records.length
      if (f.large) return response({type: 'file', encoding: 'none', sha})
      return response({type: 'file', encoding: 'base64', sha, content: encode(JSON.stringify(f.records))})
    },
    createOrUpdateFileContents(args) {
      assert.equal(args.branch, branch)
      assert.equal(args.path, path)
      assert.equal(args.sha, 'ledger-' + f.records.length)
      f.messages.push(args.message)
      f.attempts++
      if (f.conflicts-- > 0) {
        if (f.concurrent) f.records.push(f.concurrent)
        throw conflict(f.conflictCode ?? 409)
      }
      const updated = decode(args.content)
      assert.equal(updated.length, f.records.length + 1)
      for (const old of f.records) assert.ok(updated.some(r => JSON.stringify(r) === JSON.stringify(old)))
      f.records = updated
      f.writes++
    },
    createCommitStatus(status) {
      assert.equal(status.owner, repo.owner)
      assert.equal(status.repo, repo.repo)
      assert.equal(status.context, 'CLA / Contributor License Agreement')
      assert.ok(all().some(item => item.pr.head.sha === status.sha))
      if (Number.isSafeInteger(f.runId) && f.runId > 0) {
        assert.ok([...all().map(item => link(item.tip)), runUrl(f.runId)].includes(status.target_url))
      } else {
        assert.equal(status.target_url, undefined)
      }
      f.statusCalls.push(status)
      f.statuses.push(status.state)
    }
  }
  const pulls = {
    get({pull_number}) {
      f.reads++
      return response(structuredClone(byNumber(pull_number).pr))
    },
    list({state, base}) {
      assert.equal(state, 'open')
      f.lists.push(base)
      return all().map(item => item.pr).filter(p => p.state === state && (!base || p.base.ref === base))
        .map(({commits, ...summary}) => structuredClone(summary))
    },
    listCommits({pull_number}) { return byNumber(pull_number).commits }
  }
  const issues = {
    listComments({issue_number}) { return byNumber(issue_number).comments },
    createComment({issue_number, body}) {
      assert.ok(body.startsWith(marker))
      byNumber(issue_number).comments.push({id: nextId++, user: bot, body, updated_at: f.clock})
    },
    updateComment({comment_id, body}) {
      const existing = all().flatMap(item => item.comments).find(c => c.id === comment_id)
      assert.equal(existing.user, bot)
      existing.body = body
      existing.updated_at = f.clock
      f.updates++
    }
  }
  const github = {
    rest: {git, issues, pulls, repos},
    paginate(method, params) {
      assert.equal(params.per_page, 100)
      assert.equal(params.owner, repo.owner)
      assert.equal(params.repo, repo.repo)
      return method(params)
    },
    graphql(query, vars) {
      assert.match(query, /object\(oid: \$oid\)/)
      assert.match(query, /authors\(first: 100, after: \$after\)/)
      assert.deepEqual(vars, {...repo, oid: head, after: null})
      const authors = {nodes: f.actors, totalCount: f.actors.length, pageInfo: {hasNextPage: !!f.truncated}}
      return {repository: {object: {authors}}}
    }
  }
  f.github = github
  f.run = async ({user, body, action, issue = true, attempt = 1, eventSha = f.tip,
                  sender = user, overrides = {}, ref, number = pr.number} = {}) => {
    const id = nextId++
    const payload = {
      repository: {html_url: url, default_branch: 'main'}, sender,
      action: action ?? (user ? 'created' : 'opened'),
      pull_request: user || ref ? undefined : {number},
      issue: {number, pull_request: issue ? {} : undefined, state: 'open'},
      comment: user && {id, user, body, html_url: url + '/pull/' + number + '#issuecomment-' + id,
                        created_at: now, updated_at: now, ...overrides}
    }
    const before = f.statuses.length
    await execute(github, {eventName: ref ? 'push' : user ? 'issue_comment' : 'pull_request_target',
                           payload, repo, ref, sha: eventSha, runId: f.runId},
                  {env: {GITHUB_RUN_ATTEMPT: String(attempt)}}, {warning: msg => f.warnings.push(msg)}, Clock)
    return f.statuses.slice(before).at(-1)
  }
  f.sign = (user, options) => f.run({user, body: phrase, ...options})
  return f
}

function assertSigningPrompt(body) {
  const [disclosure, block, suffix] = body.split('\n\n').slice(-3)
  assert.equal(block, '```text\n' + phrase + '\n```')
  assert.match(suffix, /authorized to bind.*a space and `on behalf of <Entity Legal Name>`.*same line.*full legal name/)
  assert.equal(disclosure.split('\n').length, 3)
  assert.match(disclosure, /You keep your copyright.*commercial and proprietary licensing/)
  assert.match(disclosure, /Only sign if you have authority.*employer or client permission for commercial relicensing/)
  assert.match(disclosure, /Your GitHub account and signature record will be stored publicly on `cla-signatures`/)
}

test('fork PR, orphan bootstrap, exact bytes, status context, idempotence and rename', async () => {
  const f = fixture()
  assert.equal(await f.run(), 'failure')
  assert.equal(f.records, null)
  assert.match(f.comments[0].body, /@alice/)
  assertSigningPrompt(f.comments[0].body)
  assert.equal(await f.sign(alice), 'success')
  assert.deepEqual(f.statuses, ['pending', 'failure', 'pending', 'success'])
  assert.deepEqual(f.bootstrap, ['blob', 'tree', 'commit', 'ref'])
  assert.deepEqual(f.records, [{
    user_id: 1, login: 'alice', cla_path: 'CLA.md', cla_sha256: sha256(f.files.get(base)),
    cla_blob_sha: blobId(f.files.get(base)), cla_commit_sha: base,
    signing_capacity: 'individual', entity_name: null, signed_phrase: phrase,
    workflow_run_id: 123, pr_number: 7, comment_id: 102,
    comment_url: url + '/pull/7#issuecomment-102', signed_at: now
  }])
  assert.equal(f.updates, 1)
  assert.match(f.comments[0].body, /on file/)
  assert.doesNotMatch(f.comments[0].body, /You keep your copyright|I hereby sign/)
  assert.equal(await f.sign(alice), 'success')
  f.pr.user = {...alice, login: 'renamed'}
  f.commits = [commit(f.pr.user)]
  assert.equal(await f.run({action: 'synchronize'}), 'success')
  assert.equal(f.writes, 0)
  assert.equal(f.updates, 2)
  assert.equal(f.comments.length, 1)
  f.pr.number++
  f.comments = []
  f.pr.head.repo.fork = false
  assert.equal(await f.run(), 'success')
  assert.deepEqual(f.comments, [])
  f.pr.user = {...bob, login: 'alice'}
  assert.equal(await f.run(), 'failure')
})

test('entity signatures preserve the exact legal name and canonical single line', async () => {
  for (const name of ['Acme, Inc.', 'Example GmbH & Co. KG', "O'Reilly Media, Inc.",
                      'Acme (NZ) Limited', 'Samsung Electronics (UK) Limited', '(주)', '（株）',
                      '(주)삼성', '（株）テスト', 'A (B) (C)', 'Acme ((NZ))',
                      'Société Générale S.A.', '3M Company', '東京', 'Éire & Sons Ltd.', '𐐀'.repeat(160)]) {
    const f = fixture()
    assert.equal(await f.sign(alice, {body: entityPhrase(name) + '  \r\n'}), 'success')
    const [record] = f.records
    assert.equal(record.signing_capacity, 'entity')
    assert.equal(record.entity_name, name)
    assert.equal(record.signed_phrase, entityPhrase(name))
    assert.equal(await f.run({user: alice, body: 'recheck'}), 'success')
    assert.equal(f.records.length, 1)
  }
})

test('entity names stay out of bot comments, status descriptions and both commit message paths', async () => {
  const f = fixture()
  f.commits = [commit(bob)]
  for (const name of ['Distinctive Corp.', 'DISTINCTIVE Corp.', 'DISTINCTIVE Corp.']) {
    assert.equal(await f.sign(alice, {body: entityPhrase(name)}), 'failure')
    assert.doesNotMatch(f.comments[0].body, /distinctive/i)
  }
  assert.deepEqual(f.records.map(r => r.entity_name), ['Distinctive Corp.', 'DISTINCTIVE Corp.'])
  assert.deepEqual(f.messages, Array(2).fill('Record CLA signature from GitHub user 1'))
  for (const call of f.statusCalls) assert.doesNotMatch(call.description, /distinctive/i)
})

test('only the latest active capacity and entity deduplicate a new comment on the same CLA', async () => {
  const f = fixture()
  const a = entityPhrase('Acme Corp.')
  const b = entityPhrase('Beta LLC')
  for (const [body, count] of [[phrase, 1], [phrase, 1], [a, 2], [a, 2], [b, 3], [phrase, 4]]) {
    assert.equal(await f.sign(alice, {body}), 'success')
    assert.equal(f.records.length, count)
  }
  assert.equal(await f.sign(alice, {body: a, overrides: {id: f.records[1].comment_id}}), 'success')
  assert.equal(f.writes, 3)
  assert.deepEqual(f.records.map(r => [r.signing_capacity, r.entity_name, r.signed_phrase]), [
    ['individual', null, phrase], ['entity', 'Acme Corp.', a],
    ['entity', 'Beta LLC', b], ['individual', null, phrase]
  ])
  assert.ok(f.records.every(r => r.cla_sha256 === sha256(f.files.get(base))))
})

test('legacy records count as individual signatures and remain intact when superseded', async () => {
  const f = fixture()
  await f.sign(alice)
  const {signing_capacity, entity_name, ...legacy} = f.records[0]
  f.records = [legacy]
  assert.equal(await f.run(), 'success')
  assert.equal(await f.sign(alice), 'success')
  assert.equal(f.writes, 0)
  assert.equal(await f.sign(alice, {body: entityPhrase('Acme Ltd')}), 'success')
  assert.equal(f.writes, 1)
  assert.deepEqual(f.records[0], legacy)
  assert.equal(f.records[1].entity_name, 'Acme Ltd')
})

test('inactive entity records neither satisfy the check nor mask the latest active signature', async () => {
  const f = fixture()
  const body = entityPhrase('Acme Ltd')
  await f.sign(alice, {body})
  const [active] = f.records
  const inactive = [
    {...active, signed_phrase: phrase},
    {...active, entity_name: 'Different Ltd'},
    {...active, signed_phrase: 'Historical assent'},
    {...active, cla_sha256: sha256('older CLA'), entity_name: 'Other Ltd', signed_phrase: entityPhrase('Other Ltd')}
  ]
  f.records = inactive
  assert.equal(await f.run(), 'failure')
  f.records = [active, ...inactive]
  assert.equal(await f.sign(alice, {body}), 'success')
  assert.equal(f.writes, 0)
})

test('partial, inconsistent or invalid capacity fields fail closed even for historical phrases', async () => {
  const f = fixture()
  f.commits = [commit(bob)]
  await f.sign(alice)
  const [record] = f.records
  for (const [signing_capacity, entity_name] of [
    [undefined, null], [undefined, 'Acme'], [null, null], ['other', null],
    ['individual', undefined], ['individual', 'Acme'], ['entity', undefined],
    ['entity', null], ['entity', 42], ['entity', 'Acme '], ['entity', 'Acme\nLtd'],
    ['entity', 'Your Company'], ['entity', 'AC\u200bME'], ['entity', 'A'.repeat(161)],
    ['entity', '"Your Company"'], ['entity', 'TODO!'], ['entity', 'foo@bar']
  ]) {
    f.records = [{...record, signing_capacity, entity_name, signed_phrase: 'Historical assent'}]
    await assert.rejects(f.sign(bob), /Invalid signature ledger/)
    assert.equal(f.statuses.at(-1), 'failure')
    assert.equal(f.attempts, 0)
  }
})

test('invalid entity names always get the same static guidance and never create a ledger', async () => {
  const f = fixture()
  let guidance
  for (const name of [
    '<Entity Legal Name>', 'Entity Legal Name', 'Your Company', 'Your Company Name',
    'Your Organization', 'Your Organization Name', 'Company Name', 'Organization Name',
    'Entity Name', 'Legal Name', 'eXample CORP', 'TODO', 'TBD', 'N/A', 'none', 'ＴＯＤＯ',
    '"Entity Legal Name"', 'Entity Legal Name.', '“Your Company”', '"Your Company"',
    'TODO:', 'TODO!', 'N/A.', '…TODO…', '“ ＴＯＤＯ ”!', 'foo@bar', '@mention', 'Acme ＠user',
    '"Acme"', '“Acme”', "'Acme'", '「Acme」', '«Acme»',
    '()', '(--)', 'Acme ()', 'Acme （--）', 'Acme (NZ', 'Acme )( Ltd', 'a.', '--', '(TODO)',
    '((A))', '(Entity Legal Name)', 'Acme\u034fLtd', 'Acme\ufe0fLtd',
    '', ' ', 'X', 'A.', '---', '..', 'A'.repeat(161), ' Acme', 'Acme  Ltd',
    'Acme\nLtd', 'Acme\rLtd', 'Acme\tLtd', 'Acme\u00a0Ltd', 'Acme\u2028Ltd', 'Acme\u2029Ltd',
    'Acme\u202eLtd', 'Acme\u200bLtd', 'Acme\u0000Ltd', 'Acme\ud800Ltd', 'Acme\u007fLtd',
    '[Evil](https://x)', '<img src=x>', 'Acme\n@everyone',
    ...[...'`<>[]()\\'].map(ch => 'Acme' + ch + 'Ltd')
  ]) {
    assert.equal(await f.sign(alice, {body: entityPhrase(name)}), 'failure', JSON.stringify(name))
    const visible = f.comments[0].body.replace(/^<!-- invalid-entity 1 \d+ \d+ -->$/m, '')
    guidance ??= visible
    assert.equal(visible, guidance)
  }
  assert.equal(await f.sign(alice, {body: phrase + ' on behalf ofAcme'}), 'failure')
  assert.match(guidance, /Invalid entity signature.*single line.*replace `<Entity Legal Name>`.*full legal name/)
  assert.match(guidance, /No Markdown, HTML, or control characters/)
  assert.doesNotMatch(guidance, /Acme|Evil|@everyone|img src|TODO|foo@bar|@mention/)
  assertSigningPrompt(guidance)
  assert.equal(f.comments.length, 1)
  assert.match(f.comments[0].body, /<!-- invalid-entity 1 \d+ \d+ -->/)
  assert.deepEqual(f.bootstrap, [])
  assert.equal(f.records, null)
})

test('spacing and case mistakes in the entity suffix get guidance without accepting assent', async () => {
  const f = fixture()
  await f.sign(alice)
  for (const suffix of ['  on behalf of Acme', ' On Behalf Of Acme', '\non behalf of Acme',
                        ' on  behalf of Acme', ' on behalf\nof Acme', ' on behalf of', ', on behalf of Acme']) {
    assert.equal(await f.sign(alice, {body: phrase + suffix}), 'failure', suffix)
    assert.match(f.comments[0].body, /Invalid entity signature/)
    assert.doesNotMatch(f.comments[0].body, /Acme|on file/)
    assert.equal(await f.sign(alice), 'success')
  }
  assert.equal(f.records.length, 1)
})

test('a malformed capacity switch fails for a signed opener, author or co-author until corrected or rechecked', async () => {
  const f = fixture()
  const carol = {id: 4, login: 'carol', type: 'User'}
  f.commits = [commit(bob, 'Change\n\nCo-authored-by: Carol <c@example.org>')]
  f.actors = [actor('b@example.org', bob), actor('c@example.org', carol)]
  await f.sign(alice)
  await f.sign(bob)
  assert.equal(await f.sign(carol), 'success')
  const original = structuredClone(f.records)
  for (const user of [alice, bob, carol]) {
    assert.equal(await f.sign(user, {body: entityPhrase('Secret\n@everyone')}), 'failure')
    assert.match(f.comments[0].body, /Invalid entity signature/)
    assert.doesNotMatch(f.comments[0].body, /Secret|@everyone|Signatures needed|on file/)
    assertSigningPrompt(f.comments[0].body)
    assert.deepEqual(f.records, original)
    assert.equal(await f.run({user, body: 'recheck'}), 'success')
    assert.doesNotMatch(f.comments[0].body, /Invalid entity signature/)
  }
  assert.equal(await f.sign(bob, {body: entityPhrase('TODO')}), 'failure')
  assert.equal(await f.run({action: 'synchronize'}), 'failure')
  assert.equal(await f.sign(alice), 'failure')
  assert.equal(await f.run({user: carol, body: 'recheck'}), 'failure')
  assert.match(f.comments[0].body, /Invalid entity signature/)
  assert.equal(await f.sign(bob, {body: entityPhrase('Beta LLC')}), 'success')
  assert.equal(f.records.at(-1).entity_name, 'Beta LLC')
})

test('failed switches are independent and stop blocking when an author leaves the PR', async () => {
  const f = fixture()
  f.commits = [commit(bob)]
  await f.sign(alice)
  assert.equal(await f.sign(bob), 'success')
  const body = entityPhrase('TODO')
  assert.equal(await f.sign(alice, {body}), 'failure')
  assert.equal(await f.sign(bob, {body}), 'failure')
  assert.equal(await f.sign(alice), 'failure')
  f.commits = [commit(alice)]
  assert.equal(await f.run({action: 'synchronize'}), 'success')
  assert.equal(f.records.length, 2)
})

test('bystander commands do nothing, but the maintainer can recheck', async () => {
  const f = fixture()
  await f.run()
  assert.equal(await f.sign(alice), 'success')
  const before = structuredClone([f.statuses, f.comments, f.records])
  for (const body of [phrase, entityPhrase('Acme Ltd'), 'recheck', entityPhrase('<Entity Legal Name>'),
                      entityPhrase('@mention'), phrase + '  On Behalf Of Acme']) {
    assert.equal(await f.sign(bob, {body}), undefined)
  }
  assert.deepEqual([f.statuses, f.comments, f.records], before)
  assert.equal(f.attempts, 0)
  assert.equal(f.updates, 1)
  const maintainer = {id: 67500255, login: 'maintainer', type: 'User'}
  assert.equal(await f.sign(maintainer), undefined)
  assert.equal(await f.run({user: maintainer, body: 'recheck'}), 'success')
  assert.deepEqual(f.statuses.slice(-2), ['pending', 'success'])
})

test('closed and ledger-targeted PRs exit before resolving malformed signers', async () => {
  for (const closed of [true, false]) {
    const f = fixture()
    if (closed) f.pr.state = 'closed'
    else f.pr.base.ref = branch
    f.github.paginate = () => assert.fail('unexpected contributor or comment lookup')
    assert.equal(await f.sign(alice, {body: entityPhrase('TODO')}), undefined)
    assert.deepEqual([f.statuses, f.comments, f.records], [[], [], null])
  }
})

test('a signature belongs only to the commenter, even on another person’s PR', async () => {
  const f = fixture()
  f.commits = [commit(bob)]
  assert.equal(await f.sign(bob), 'failure')
  assert.deepEqual(f.records.map(r => r.user_id), [bob.id])
  assert.match(f.comments[0].body, /@alice/)
  assert.equal(await f.sign(alice), 'success')
  assert.equal(f.writes, 1)
})

test('all linked authors across pages count independently of the opener', async () => {
  const f = fixture()
  f.pr.commits = 101
  f.commits = Array.from({length: 100}, (_, i) => commit(alice, 'ok', String(i)))
  f.commits.push(commit(bob))
  assert.equal(await f.sign(alice), 'failure')
  assert.match(f.comments[0].body, /@bob/)
  assert.equal(await f.sign(bob), 'success')
  f.commits = [commit(bob)]
  f.pr.commits = 1
  f.pr.user = {id: 5, login: 'opener'}
  assert.equal(await f.run(), 'failure')
  assert.match(f.comments[0].body, /@opener/)
})

test('co-author trailers need GitHub attribution and a separate signature', async () => {
  const f = fixture()
  const email = 'bob@example.org'
  f.commits = [commit(alice, 'Change\n\ncO-AuThOrEd-By: Alice <' + email + '>')]
  f.actors = [actor('a@example.org', alice), actor(email, bob)]
  assert.equal(await f.sign(alice), 'failure')
  assert.match(f.comments[0].body, /@bob/)
  assert.equal(await f.sign(bob), 'success')
  for (const actors of [[], [actor(email, null)], [actor('wrong@example.org', bob)]]) {
    f.actors = [actor('a@example.org', alice), ...actors]
    assert.equal(await f.run(), 'failure')
    assert.ok(!f.comments[0].body.includes(email))
  }
  f.actors = [actor('a@example.org', alice), actor(email, bob)]
  f.truncated = true
  assert.equal(await f.run(), 'failure')
  f.truncated = false
  f.commits = [commit(alice, 'Change\n\nCo-authored-by: bob')]
  assert.equal(await f.run(), 'failure')
})

test('a deduplicated self-co-author and a linked bot both count on a fork commit', async () => {
  const f = fixture()
  f.commits = [commit(alice, 'Change\n\nCo-authored-by: Alice <A@example.org>')]
  f.actors = [actor('a@example.org', alice)]
  assert.equal(await f.sign(alice), 'success')
  f.commits[0].commit.message += '\nCo-authored-by: Automation <bot@example.org>'
  f.actors.push(actor('bot@example.org', bot))
  assert.equal(await f.run(), 'success')
  f.actors.push(actor('other@example.org', bob))
  assert.equal(await f.run(), 'failure')
  assert.match(f.comments[0].body, /@bob/)
})

test('follow author cursors and fail closed on missing or incomplete GraphQL data', async () => {
  const f = fixture()
  f.commits = [commit(alice, 'Change\n\nCo-authored-by: Bob <b@example.org>')]
  const first = actor('a@example.org', alice)
  const last = actor('b@example.org', bob)
  const page = (nodes, endCursor, totalCount = 2) => ({repository: {object: {authors: {
    nodes, totalCount, pageInfo: {hasNextPage: !!endCursor, endCursor}
  }}}})
  const cursors = []
  f.github.graphql = (query, vars) => {
    assert.match(query, /pageInfo { hasNextPage endCursor }/)
    assert.deepEqual(vars, {...repo, oid: head, after: cursors.length % 2 ? 'more' : null})
    cursors.push(vars.after)
    return vars.after ? page([last], null) : page([first], 'more')
  }
  assert.equal(await f.sign(alice), 'failure')
  assert.match(f.comments[0].body, /@bob/)
  assert.equal(await f.sign(bob), 'success')
  assert.deepEqual(cursors, [null, 'more', null, 'more'])
  for (const result of [null, {repository: null}, {repository: {object: null}},
                        {repository: {object: {authors: {nodes: [last]}}}},
                        page(null), page([null, last]), page([first, last], null, 3),
                        page([last], 'repeated', 5)]) {
    f.github.graphql = () => result
    assert.equal(await f.run(), 'failure')
    assert.match(f.comments[0].body, /invalid co-author/)
    assert.doesNotMatch(f.comments[0].body, /example.org/)
  }
})

test('unlinked and incomplete identities fail privately, recheck sees newly linked email', async () => {
  const f = fixture()
  f.commits = [commit(null)]
  f.commits[0].commit.author = {email: 'private@example.org'}
  assert.equal(await f.sign(alice), 'failure')
  assert.match(f.comments[0].body, /Link each commit email/)
  assert.doesNotMatch(f.comments[0].body, /private@example/)
  f.commits = [commit({login: alice.login})]
  assert.equal(await f.run(), 'failure')
  f.commits = [commit(alice)]
  assert.equal(await f.run({user: alice, body: 'recheck'}), 'success')
  assert.equal(f.records.length, 1)
})

test('changed CLA requires new assent, with no cross-version replays', async () => {
  const f = fixture()
  assert.equal(await f.sign(alice), 'success')
  f.tip = revised
  const bytes = Buffer.from('Revised CLA\r\n')
  f.files.set(revised, bytes)
  assert.equal(await f.run({action: 'reopened'}), 'failure')
  assert.match(f.comments[0].body, /@alice/)
  assert.ok(f.comments[0].body.includes(link(revised)))
  assert.ok(!f.comments[0].body.includes(link(base)))
  assert.equal(await f.sign(alice, {eventSha: base, overrides: at(earlier)}), 'failure')
  assert.equal(f.records.length, 1)
  assert.match(f.comments[0].body, /CLA\.md was updated.*re-read.*re-sign/)
  assertSigningPrompt(f.comments[0].body)
  assert.equal(await f.sign(alice, {attempt: 2}), 'failure')
  assert.equal(await f.sign(alice, {overrides: {id: f.records[0].comment_id}}), 'failure')
  f.runId = 9876543210
  assert.equal(await f.sign(alice), 'success')
  assert.equal(f.records.length, 2)
  assert.equal(f.records[1].workflow_run_id, f.runId)
  assert.equal(f.records[1].cla_commit_sha, revised)
  assert.equal(f.records[1].signed_phrase, phrase)
  assert.equal(f.records[1].cla_sha256, sha256(bytes))
  assert.equal(f.records[1].cla_blob_sha, blobId(bytes))
  assert.equal(f.pr.base.sha, base)
  assert.doesNotMatch(f.comments[0].body, /re-sign/)
  assert.equal(await f.sign(alice, {eventSha: base}), 'success')
  assert.doesNotMatch(f.comments[0].body, /re-sign/)
  assert.equal(f.records.length, 2)
})

test('stale capacity changes fail until resolved, even with an active signature on the target CLA', async () => {
  const a = entityPhrase('Acme Corp.')
  const b = entityPhrase('ACME Corp.')
  for (const [current, requested] of [[phrase, a], [a, b], [b, phrase]]) {
    const f = fixture()
    f.clock = now
    f.files.set(revised, Buffer.from('Different default terms'))
    assert.equal(await f.sign(alice, {body: current}), 'success')
    f.pr.base.ref = 'release'
    const before = structuredClone(f.records)
    const stale = body => f.sign(alice, {body, eventSha: revised})
    assert.equal(await stale(current), 'success')
    assert.equal(await stale(requested), 'failure')
    assert.match(f.comments[0].body, /CLA\.md was updated.*re-read.*re-sign/)
    assert.doesNotMatch(f.comments[0].body, /on file|acme/i)
    assertSigningPrompt(f.comments[0].body)
    assert.equal(await f.run({action: 'synchronize'}), 'failure')
    assert.equal(await f.run({user: bob, body: 'recheck'}), undefined)
    assert.deepEqual(f.records, before)
    assert.equal(await f.run({user: alice, body: 'recheck'}), 'success')
    assert.equal(f.records.at(-1).signed_phrase, current)
    assert.equal(await stale(requested), 'failure')
    assert.equal(await f.sign(alice, {body: requested, eventSha: revised, overrides: at(later)}), 'success')
    assert.equal(f.records.at(-1).signed_phrase, requested)
    assert.doesNotMatch(f.comments[0].body, /re-sign/)
  }
})

test('an agreement change during verification updates the link without carrying assent forward', async () => {
  for (const identical of [false, true]) {
    const f = fixture()
    f.files.set(revised, identical ? f.files.get(base) : Buffer.from('New terms'))
    const get = f.github.rest.pulls.get
    f.github.rest.pulls.get = args => {
      const result = get(args)
      if (f.reads === 2) f.tip = revised
      return result
    }
    assert.equal(await f.sign(alice), identical ? 'success' : 'failure')
    assert.equal(f.baseReads, 2)
    assert.equal(f.statusCalls.at(-1).target_url, link(revised))
    assert.equal(f.records.length, 1)
    assert.equal(f.records[0].cla_blob_sha, blobId(f.files.get(base)))
    if (!identical) {
      assert.match(f.comments[0].body, /CLA\.md was updated.*re-read.*re-sign/)
      assert.ok(f.comments[0].body.includes(link(revised)))
      assertSigningPrompt(f.comments[0].body)
      assert.equal(await f.run(), 'failure')
      assert.equal(await f.sign(alice), 'success')
    }
  }
})

test('missing event CLA cannot grant assent to a newly introduced agreement', async () => {
  const f = fixture()
  const get = f.github.rest.repos.getContent
  f.github.rest.repos.getContent = args => {
    if (args.ref === 'old') throw conflict(404)
    return get(args)
  }
  assert.equal(await f.sign(alice, {eventSha: 'old'}), 'failure')
  assert.match(f.comments[0].body, /re-read.*re-sign/)
  assert.equal(f.records, null)
})

test('a retargeted PR with different terms needs a matching prompt before signing', async () => {
  const f = fixture()
  await f.run()
  f.pr.base.ref = 'release/v1'
  f.tip = revised
  f.files.set(revised, Buffer.from('Release terms'))
  const sign = (time = now) => f.sign(alice, {eventSha: base, overrides: at(time)})
  f.clock = now
  assert.equal(await sign(), 'failure')
  assert.ok(f.comments[0].body.includes(link(revised)))
  assert.equal(promptLine(f), `<!-- CLA.md ${blobId(f.files.get(revised))} 2026-12-30T23:59:59.000Z -->`)
  assert.equal(await sign(), 'failure')
  assert.equal(f.records, null)
  assert.equal(await sign(later), 'success')
  assert.equal(f.records[0].cla_sha256, sha256(f.files.get(revised)))
  assert.equal(f.records[0].cla_commit_sha, revised)
})

test('only exact created PR comments trigger the signing flow', async () => {
  const f = fixture()
  for (const body of ['> ' + phrase, '    ' + phrase, phrase + '.', phrase + ' extra', phrase + '\nmore',
                      'They said ' + phrase, '`' + phrase + '`', 'recheck please']) {
    await f.run({user: alice, body})
  }
  await f.sign(alice, {issue: false})
  await f.sign(alice, {action: 'edited'})
  await f.sign(bot)
  await f.run({user: bot, body: 'recheck'})
  assert.equal(f.reads, 0)
  f.pr.state = 'closed'
  await f.sign(alice)
  assert.deepEqual(f.statuses, [])
  f.pr.state = 'open'
  assert.equal(await f.sign(alice, {sender: bob}), 'failure')
  assert.equal(await f.sign(alice, {overrides: {updated_at: 'later'}}), 'failure')
  assert.equal(await f.sign(alice, {overrides: {performed_via_github_app: {}}}), 'failure')
  const body = entityPhrase('Acme Ltd')
  assert.equal(await f.sign(alice, {body, sender: bob}), 'failure')
  assert.equal(await f.sign(alice, {body, attempt: 2}), 'failure')
  assert.equal(await f.sign(alice, {body, overrides: {updated_at: 'later'}}), 'failure')
  assert.equal(await f.sign(alice, {body, overrides: {performed_via_github_app: {}}}), 'failure')
  assert.equal(f.records, null)
  assert.equal(await f.sign(alice, {body: phrase + '\r\n'}), 'success')
  assert.equal(f.records[0].signed_phrase, phrase)
  assert.equal(await f.run({user: alice, body: 'recheck\n'}), 'success')
})

test('only the maintainer ID and named automation are exempt', async () => {
  const f = fixture()
  for (const user of [{id: 67500255, login: 'maintainer'}, bot,
                      {...bot, login: 'dependabot[bot]'}, {...bot, login: 'Renovate[bot]'}]) {
    f.pr.user = user
    f.commits = [commit(user)]
    assert.equal(await f.run(), 'success')
  }
  const unknown = {...bot, login: 'random-evil[bot]'}
  f.commits = [commit(unknown)]
  assert.equal(await f.sign(unknown), undefined)
  assert.equal(await f.run(), 'failure')
  assert.equal(f.records, null)
  assert.match(f.comments[0].body, /random-evil/)
  f.commits = [commit({...bot, type: 'User'})]
  assert.equal(await f.run(), 'failure')
  assert.match(f.comments[0].body, /@github-actions\[bot\]/)
})

test('ignore forged markers and update only the existing bot comment', async () => {
  const f = fixture()
  f.comments.push({user: alice, body: marker}, {user: {...bot, login: 'other[bot]'}, body: marker})
  await f.run()
  await f.run()
  assert.equal(f.updates, 0)
  assert.equal(f.comments.length, 3)
  await f.sign(alice)
  assert.equal(f.updates, 1)
  assert.equal(f.comments.length, 3)
})

test('retry writes against fresh ledger state, including a branch creation race', async () => {
  const f = fixture()
  await f.sign(alice)
  f.commits = [commit(bob)]
  f.large = true
  f.concurrent = {...f.records[0], user_id: 4, login: 'other', comment_id: 10}
  f.conflicts = 1
  assert.equal(await f.sign(bob), 'success')
  assert.equal(f.attempts, 2)
  assert.deepEqual(f.records.map(r => r.user_id), [4, 1, 2])
  const g = fixture()
  g.race = f.concurrent
  assert.equal(await g.sign(alice), 'success')
  assert.deepEqual(g.records.map(r => r.user_id), [4, 1])
})

test('same-signer conflict retries use the newest comment and deduplicate only exact matches', async () => {
  for (const status of [409, 422]) {
    for (const [id, name, write] of [[99, 'First Ltd', true], [99, 'Second Ltd', false], [102, 'Later Ltd', true]]) {
      const f = fixture()
      await f.sign(alice, {overrides: {id: 98}})
      f.conflictCode = status
      f.conflicts = 1
      f.concurrent = {...f.records[0], comment_id: id, signing_capacity: 'entity',
                      entity_name: name, signed_phrase: entityPhrase(name)}
      assert.equal(await f.sign(alice, {body: entityPhrase('Second Ltd')}), 'success')
      assert.equal(f.writes, Number(write))
      assert.equal(f.records.at(-1).entity_name, id === 102 ? name : 'Second Ltd')
      if (id === 102) assert.deepEqual(f.records.map(r => r.comment_id), [98, 101, 102])
    }
  }
})

test('a delayed switch cannot override a later signature or resolve a failed switch by replay', async () => {
  const f = fixture()
  await f.sign(alice)
  await f.sign(alice, {body: entityPhrase('Latest Ltd')})
  assert.equal(await f.sign(alice, {overrides: at(earlier)}), 'success')
  assert.deepEqual(f.records.map(r => r.comment_id), [102, 100, 101])
  assert.equal(f.records.at(-1).entity_name, 'Latest Ltd')
  assert.equal(await f.sign(alice, {body: entityPhrase('TODO')}), 'failure')
  assert.equal(await f.sign(alice, {overrides: {id: f.records[0].comment_id}}), 'failure')
  assert.equal(f.records.length, 3)
})

test('retry a 422 after ledger advancement but stop on unchanged protected branches', async () => {
  const f = fixture()
  await f.sign(alice)
  f.commits = [commit(bob)]
  f.conflictCode = 422
  f.conflicts = 1
  f.concurrent = {...f.records[0], user_id: 4, login: 'other', comment_id: 10}
  assert.equal(await f.sign(bob), 'success')
  assert.deepEqual(f.records.map(r => r.user_id), [4, 1, 2])
  for (const status of [403, 422]) {
    const g = fixture()
    g.github.rest.git.createRef = () => { throw conflict(status) }
    await assert.rejects(g.sign(alice), new RegExp(String(status)))
    assert.deepEqual(g.bootstrap, ['blob', 'tree', 'commit'])
    assert.equal(g.records, null)
    assert.equal(g.statuses.at(-1), 'failure')
    assert.match(g.statusCalls.at(-1).description, /cla-signatures.*branch rules/)
  }
})

test('failed status writes preserve the original exception and try to signal failure', async () => {
  for (const failedState of ['pending', 'success', 'failure']) {
    const f = fixture()
    const create = f.github.rest.repos.createCommitStatus
    const original = conflict(503)
    let failed = false
    f.github.rest.repos.createCommitStatus = args => {
      if (!failed && args.state === failedState) {
        failed = true
        throw original
      }
      return create(args)
    }
    await assert.rejects(failedState === 'failure' ? f.run() : f.sign(alice), e => e === original)
    assert.equal(f.statuses.at(-1), 'failure')
    assert.equal(f.statusCalls.at(-1).target_url, runUrl(f.runId))
    if (failedState === 'pending') assert.equal(f.records, null)
  }
  const f = fixture()
  const original = conflict(403)
  f.github.rest.repos.createCommitStatus = ({state}) => {
    throw state === 'pending' ? original : conflict(422)
  }
  await assert.rejects(f.run(), e => e === original)
  assert.match(f.warnings[0], /Could not publish/)
  assert.equal(f.records, null)
})

test('unavailable base ref, retarget or closure during verification cannot pass', async () => {
  const f = fixture()
  f.github.rest.git.getRef = () => { throw conflict(404) }
  await assert.rejects(f.sign(alice), /404/)
  assert.deepEqual(f.statuses, ['failure'])
  assert.equal(f.statusCalls[0].target_url, runUrl(f.runId))
  assert.equal(f.records, null)
  for (const change of [pr => { pr.base.ref = 'other' }, pr => { pr.state = 'closed' }]) {
    const g = fixture()
    const get = g.github.rest.pulls.get
    g.github.rest.pulls.get = args => {
      const result = get(args)
      if (g.reads === 2) change(result.data)
      return result
    }
    assert.equal(await g.sign(alice), 'failure')
    assert.match(g.statusCalls.at(-1).description, /Pull request changed/)
  }
})

test('exhausted conflicts and invalid ledgers fail closed', async () => {
  const f = fixture()
  await f.sign(alice)
  f.commits = [commit(bob)]
  f.conflicts = 10
  await assert.rejects(f.sign(bob), /409/)
  assert.equal(f.attempts, 3)
  assert.equal(f.statuses.at(-1), 'failure')
  f.records = [{}]
  await assert.rejects(f.run(), /Invalid signature ledger/)
  assert.equal(f.statuses.at(-1), 'failure')
})

const invalidRunIds = [undefined, null, '123', 0, -1, 1.5, Number.MAX_SAFE_INTEGER + 1]

test('malformed audit fields fail closed before any ledger update', async () => {
  const f = fixture()
  await f.sign(alice)
  f.commits = [commit(bob)]
  const valid = f.records[0]
  for (const [field, values] of Object.entries({
    cla_commit_sha: [undefined, [base], base.slice(1), base + '0', 'z'.repeat(40)],
    cla_sha256: [[valid.cla_sha256], null],
    cla_blob_sha: [[valid.cla_blob_sha], null],
    comment_id: [0, -1],
    pr_number: [0, -1],
    comment_url: [1, ' ', {}],
    signed_at: [[now], 1, '1', 'not a timestamp'],
    signed_phrase: [undefined, '', 123],
    workflow_run_id: invalidRunIds
  })) {
    for (const value of values) {
      f.records = [{...valid, [field]: value}]
      await assert.rejects(f.sign(bob), /Invalid signature ledger/, field)
      assert.equal(f.statuses.at(-1), 'failure')
      assert.equal(f.attempts, 0)
    }
  }
})

test('malformed comment metadata cannot create an unreadable ledger', async () => {
  for (const overrides of [{id: 0}, {html_url: null}, {created_at: 'bad', updated_at: 'bad'}]) {
    const f = fixture()
    await assert.rejects(f.sign(alice, {overrides}), /Invalid signature record/)
    assert.deepEqual(f.bootstrap, [])
    assert.equal(f.statuses.at(-1), 'failure')
  }
})

test('invalid run IDs and base SHAs cannot bootstrap a signature', async () => {
  for (const runId of invalidRunIds) {
    const f = fixture()
    f.runId = runId
    await assert.rejects(f.sign(alice), /Invalid workflow run ID/)
    assert.deepEqual(f.statuses, ['failure'])
    assert.deepEqual(f.bootstrap, [])
  }
  const f = fixture()
  f.tip = 'invalid'
  await assert.rejects(f.sign(alice), /Invalid base commit SHA/)
  assert.deepEqual(f.statuses, ['failure'])
  assert.deepEqual(f.bootstrap, [])
})

test('historical phrases remain readable but only the exact current phrase counts', async () => {
  const f = fixture()
  await f.sign(alice)
  const previous = {...f.records[0], signed_phrase: phrase + '.'}
  f.records = [previous]
  assert.equal(await f.run(), 'failure')
  assertSigningPrompt(f.comments[0].body)
  assert.equal(await f.sign(alice), 'success')
  assert.deepEqual(f.records[0], previous)
  assert.equal(f.records[1].signed_phrase, phrase)
  assert.equal(await f.run(), 'success')
})

test('incomplete, oversized or changing PR snapshots never pass', async () => {
  const f = fixture()
  for (const count of [2, 251]) {
    f.pr.commits = count
    assert.equal(await f.sign(alice), 'failure')
    assert.match(f.comments[0].body, /250/)
  }
  f.pr.commits = 1
  f.commits = [commit(alice, 'stale', 'old')]
  assert.equal(await f.run(), 'failure')
  f.commits = [commit(alice)]
  const get = f.github.rest.pulls.get
  let calls = 0
  f.github.rest.pulls.get = args => {
    const result = get(args)
    if (++calls === 2) result.data.head.sha = 'changed'
    return result
  }
  assert.equal(await f.run(), 'failure')
})

test('a missing ledger file or unreadable ref never bootstraps over existing history', async () => {
  const f = fixture()
  f.records = []
  const getContent = f.github.rest.repos.getContent
  f.github.rest.repos.getContent = args => {
    if (args.path === path) throw conflict(404)
    return getContent(args)
  }
  await assert.rejects(f.sign(alice), /404/)
  const getRef = f.github.rest.git.getRef
  f.github.rest.git.getRef = args => {
    if (args.ref === 'heads/' + branch) throw conflict(403)
    return getRef(args)
  }
  await assert.rejects(f.sign(alice), /403/)
  assert.deepEqual(f.bootstrap, [])
  assert.deepEqual(f.statuses, ['pending', 'failure', 'pending', 'failure'])
})

test('identical CLA bytes survive base advancement and the ledger cannot be targeted', async () => {
  const f = fixture()
  f.tip = revised
  f.files.set(revised, f.files.get(base))
  assert.equal(await f.sign(alice, {eventSha: base}), 'success')
  assert.equal(f.records[0].cla_commit_sha, revised)
  f.tip = base
  assert.equal(await f.run(), 'success')
  f.pr.base.ref = branch
  assert.equal(await f.sign(bob), undefined)
  assert.equal(f.records.length, 1)
})

test('a complete commit list can contain the head before other commits', async () => {
  const f = fixture()
  f.pr.commits = 2
  f.commits = [commit(alice), commit(bob, 'Later author date', revised)]
  assert.equal(await f.sign(alice), 'failure')
  assert.doesNotMatch(f.comments[0].body, /250/)
  assert.equal(await f.sign(bob), 'success')
  f.commits[1].sha = head
  assert.equal(await f.run(), 'failure')
  assert.match(f.comments[0].body, /250/)
})

test('null GraphQL users require an allowlisted noreply address or exact primary bot email', async () => {
  for (const [login, id] of [['dependabot[bot]', 49699333], ['renovate[bot]', 29139614],
                             ['github-actions[bot]', 41898282]]) {
    const f = fixture()
    const primary = {login, id, type: 'Bot'}
    const email = id + '+' + login + '@users.noreply.github.com'
    const trailer = 'Change\n\nCo-authored-by: Alice <a@example.org>'
    f.commits = [commit(primary, trailer)]
    f.actors = [actor(email, null), actor('a@example.org', alice)]
    assert.equal(await f.sign(alice), 'success')
    f.actors[0] = actor('automation@example.org', null)
    assert.equal(await f.run(), 'failure')
    f.commits[0].commit.author = {email: 'Automation@example.org'}
    assert.equal(await f.run(), 'success')
    f.commits[0].author = alice
    assert.equal(await f.run(), 'failure')
    f.commits = [commit(alice, 'Change\n\nCo-authored-by: Automation <' + email + '>')]
    f.actors = [actor('a@example.org', alice), actor(email, null)]
    assert.equal(await f.run(), 'success')
    for (const fake of [email + '.example.org', email.replace(login, 'unknown[bot]')]) {
      f.actors.push(actor(fake, null))
      assert.equal(await f.run(), 'failure')
      assert.doesNotMatch(f.comments[0].body, /noreply|example\.org/)
      f.actors.pop()
    }
  }
})

test('co-authors may sign interleaved after a target prompt, including a legacy prompt', async () => {
  for (const legacy of [false, true]) {
    const f = fixture()
    f.pr.base.ref = 'release'
    f.tip = revised
    f.files.set(revised, Buffer.from('Release terms'))
    f.commits = [commit(alice, 'Change\n\nCo-authored-by: Bob <b@example.org>')]
    f.actors = [actor('a@example.org', alice), actor('b@example.org', bob)]
    assert.equal(await f.run(), 'failure')
    const sha = blobId(f.files.get(revised))
    if (legacy) f.comments[0].body = marker + '\n<!-- CLA.md ' + sha + ' -->\n'
    const expected = legacy ? earlier : new Date(earlier).toISOString()
    f.clock = later
    assert.equal(await f.sign(alice, {eventSha: base}), 'failure')
    assert.equal(promptLine(f), '<!-- CLA.md ' + sha + ' ' + expected + ' -->')
    assert.equal(f.comments[0].updated_at, later)
    assert.deepEqual(f.records.map(r => r.user_id), [alice.id])
    assert.equal(await f.sign(bob, {eventSha: base}), 'success')
    assert.deepEqual(f.records.map(r => r.user_id), [alice.id, bob.id])
  }
})

test('retargeting back to the default CLA requires a fresh prompt even at the event SHA', async () => {
  const f = fixture()
  f.pr.base.ref = 'release'
  f.tip = revised
  f.files.set(revised, Buffer.from('Other terms'))
  await f.run()
  f.pr.base.ref = 'main'
  f.tip = base
  f.clock = now
  assert.equal(await f.sign(alice), 'failure')
  assert.equal(promptLine(f), '<!-- CLA.md ' + blobId(f.files.get(base)) + ' ' + new Date(now).toISOString() + ' -->')
  assert.match(f.comments[0].body, /re-read.*re-sign/)
  assert.equal(await f.sign(alice, {overrides: at(earlier)}), 'failure')
  assert.equal(await f.sign(alice), 'failure')
  assert.equal(f.records, null)
  assert.equal(await f.sign(alice, {overrides: at(later)}), 'success')
  assert.deepEqual(f.records.map(r => r.signed_at), [later])
})

test('delayed grants use their chronological predecessor and preserve the latest capacity', async () => {
  const f = fixture()
  const first = entityPhrase('First Ltd')
  const last = entityPhrase('Last Ltd')
  const sign = (body, time, id) => f.sign(alice, {body, overrides: at(time, id)})
  await sign(last, later, 10)
  await sign(first, earlier, 60)
  await sign(first, now, 20)
  await sign(phrase, now, 40)
  await sign(last, now, 30)
  assert.deepEqual(f.records.map(r => r.comment_id), [60, 30, 40, 10])
  f.records.reverse()
  await sign(last, later, 11)
  assert.equal(f.writes, 3)
  await sign(first, now, 50)
  assert.deepEqual(f.records.map(r => r.comment_id), [60, 30, 40, 50, 10])
  assert.equal(f.records.at(-1).signed_phrase, last)
})

test('a queued capacity switch between two identical signatures cannot become the latest grant', async () => {
  for (const [first, middle] of [[phrase, entityPhrase('Acme')], [entityPhrase('Beta'), phrase]]) {
    const f = fixture()
    await f.sign(alice, {body: first, overrides: at(earlier, 100)})
    // The comment is already on the PR even though its workflow runs last.
    f.comments.push({user: alice, body: middle, ...at(now, 150)})
    await f.sign(alice, {body: first, overrides: at(later, 200)})
    assert.ok(f.records.every(r => r.comment_id !== 150))
    await f.sign(alice, {body: middle, overrides: at(now, 150)})
    assert.deepEqual(f.records.map(r => r.comment_id), [100, 150, 200])
    assert.equal(f.records.at(-1).signed_phrase, first)
  }
})

test('unrelated comments do not turn a repeated signature into a new grant', async () => {
  const f = fixture()
  await f.sign(alice, {overrides: at(now, 100)})
  const body = entityPhrase('Acme')
  f.comments.push(
    {user: alice, body, ...at(now, 99)},
    {user: bob, body, ...at(now, 120)},
    {user: alice, body: entityPhrase('TODO'), ...at(now, 130)},
    {user: alice, body: phrase, ...at(now, 140)},
    {user: alice, body, ...at(now, 201)}
  )
  await f.sign(alice, {overrides: at(now, 200)})
  assert.deepEqual(f.records.map(r => r.comment_id), [100])
})

test('a later entity signature supersedes older errors and deduplicates delayed individual assent', async () => {
  const f = fixture()
  await f.sign(alice, {body: entityPhrase('Beta'), overrides: at(later, 200)})
  assert.equal(await f.sign(alice, {body: entityPhrase('TODO'), overrides: at(earlier, 99)}), 'success')
  await f.sign(alice, {overrides: at(earlier, 100)})
  await f.sign(alice, {overrides: at(now, 150)})
  assert.deepEqual(f.records.map(r => r.comment_id), [100, 200])
  assert.equal(f.records.at(-1).entity_name, 'Beta')
  assert.deepEqual(f.comments, [])
})

test('only a required signer anchors a clean recheck against delayed errors', async () => {
  const f = fixture()
  await f.sign(alice, {overrides: at(earlier, 100)})
  const maintainer = {id: 67500255, login: 'maintainer', type: 'User'}
  assert.equal(await f.run({user: maintainer, body: 'recheck'}), 'success')
  assert.deepEqual(f.comments, [])
  assert.equal(await f.run({user: alice, body: 'recheck', overrides: at(later, 200)}), 'success')
  assert.match(f.comments[0].body, /<!-- resolved 1 \d+ 200 -->/)
  assert.match(f.comments[0].body, /All required signatures are on file/)
  assert.equal(await f.sign(alice, {body: entityPhrase('TODO'), overrides: at(now, 150)}), 'success')
  assert.equal(f.comments.length, 1)
  assert.equal(f.updates, 0)
})

test('newer assent and rechecks defeat older errors, while delayed retries cannot clear newer errors', async () => {
  for (const reason of ['invalid-entity', 'changed-cla']) {
    for (const resolution of ['recheck', phrase, entityPhrase('Valid Ltd')]) {
      const f = fixture()
      f.clock = later
      f.pr.base.ref = 'release'
      f.files.set(revised, Buffer.from('Default terms'))
      await f.sign(alice, {overrides: at(earlier, 90)})
      const fail = (time, id) => f.sign(alice, {
        body: entityPhrase(reason === 'invalid-entity' ? 'TODO' : 'Other Ltd'),
        eventSha: revised, overrides: at(time, id)
      })
      assert.equal(await fail(now, 20), 'failure')
      assert.ok(f.comments[0].body.includes('<!-- ' + reason + ' 1 ' + Date.parse(now) + ' 20 -->'))
      for (const body of ['recheck', phrase]) {
        assert.equal(await f.run({user: alice, body, overrides: at(now, 19)}), 'failure')
      }
      assert.equal(await f.run({user: alice, body: resolution, overrides: at(now, 30)}), 'success')
      assert.equal(await fail(earlier, 99), 'success')
      assert.equal(await fail(now, 29), 'success')
      assert.equal(await f.run(), 'success')
      assert.doesNotMatch(f.comments[0].body, /invalid-entity|changed-cla/)
      assert.equal(await fail(later, 5), 'failure')
    }
  }
})

test('push refreshes every target PR, shares reads, and skips other branches and the ledger', async () => {
  const f = fixture()
  f.pr.base.ref = 'release/v1'
  const second = f.addPR('release/v1', 'd'.repeat(40))
  const third = f.addPR('release/v1', head)
  const unrelated = f.addPR('main', 'e'.repeat(40))
  const closed = f.addPR('release/v1', 'f'.repeat(40))
  closed.pr.state = 'closed'
  const push = () => f.run({ref: 'refs/heads/release/v1'})
  for (const ref of ['refs/heads/' + branch, 'refs/tags/release']) {
    assert.equal(await f.run({ref}), undefined)
  }
  assert.deepEqual([f.statuses, f.lists, f.ledgerReads], [[], [], 0])
  assert.equal(await push(), 'failure')
  assert.equal(await f.sign(alice), 'success')
  assert.equal(await push(), 'success')
  for (const item of [f, second, third]) assert.match(item.comments[0].body, /on file/)
  f.files.set(revised, Buffer.from('Updated terms'))
  f.tip = revised
  f.clock = now
  f.lists = []
  f.ledgerReads = f.claReads = 0
  f.statusCalls = []
  assert.equal(await push(), 'failure')
  assert.deepEqual(f.lists, ['release/v1', undefined])
  assert.deepEqual([f.claReads, f.ledgerReads], [1, 1])
  assert.deepEqual(f.statusCalls.map(s => [s.sha, s.state]), [
    [head, 'pending'], [head, 'failure'], [second.pr.head.sha, 'pending'], [second.pr.head.sha, 'failure']
  ])
  for (const item of [f, second, third]) {
    assert.equal(item.comments.length, 1)
    assert.ok(item.comments[0].body.includes(link(revised)))
    assert.match(item.comments[0].body, /@alice/)
    assertSigningPrompt(item.comments[0].body)
  }
  assert.deepEqual([unrelated.comments, closed.comments], [[], []])
  assert.equal(f.records.length, 1)
  assert.equal(await f.sign(alice, {overrides: at(later)}), 'success')
  assert.equal(await push(), 'success')
})

test('a shared head needs every open PR to pass without applying the comment to a sibling', async () => {
  const f = fixture()
  const other = f.addPR('release', head, bob, revised)
  f.files.set(revised, Buffer.from('Release terms'))
  f.addPR('stable', head, alice)
  f.addPR(branch, head, bob)
  f.addPR('closed', head, bob).pr.state = 'closed'
  f.addPR('unrelated', 'd'.repeat(40), bob)
  await f.run()
  assert.equal(await f.sign(alice), 'failure')
  assert.match(f.statusCalls.at(-1).description, /pull request #8/)
  assert.equal(f.statusCalls.at(-1).target_url, link(revised))
  assert.match(f.comments[0].body, /on file/)
  assert.deepEqual(other.comments, [])
  assert.deepEqual(f.records.map(r => r.pr_number), [7])
  assert.equal(await f.run({number: other.pr.number}), 'failure')
  assert.match(other.comments[0].body, /@bob/)
  assert.equal(await f.run({ref: 'refs/heads/main'}), 'failure')
  assert.equal(f.statusCalls.at(-1).target_url, link(revised))
  assert.equal(await f.sign(bob, {number: other.pr.number}), 'success')
  assert.deepEqual(f.records.map(r => [r.user_id, r.pr_number]), [[1, 7], [2, 8]])
  assert.equal(await f.run(), 'success')
  assert.equal(await f.sign(bob, {number: 8, body: entityPhrase('TODO')}), 'failure')
  assert.equal(await f.run(), 'failure')
  assert.equal(await f.run({user: bob, number: 8, body: 'recheck'}), 'success')
  assert.equal(await f.run(), 'success')
})

test('a missing CLA fails affected heads and a transient read error does not block later heads', async () => {
  for (const status of [404, 503]) {
    const f = fixture()
    await f.sign(alice)
    f.statusCalls = []
    f.addPR('main', revised)
    const get = f.github.rest.repos.getContent
    let attempts = 0
    f.github.rest.repos.getContent = args => {
      if (args.path === 'CLA.md' && (++attempts === 1 || status === 404)) throw conflict(status)
      return get(args)
    }
    await assert.rejects(f.run({ref: 'refs/heads/main'}), error =>
      error instanceof AggregateError && error.errors.length === (status === 404 ? 2 : 1) &&
      error.errors.every(e => e.status === status))
    assert.equal(attempts, 2)
    assert.deepEqual(f.statusCalls.map(s => [s.sha, s.state, s.target_url]), [
      [head, 'pending', link(base)], [head, 'failure', runUrl(f.runId)],
      [revised, 'pending', link(base)],
      status === 404 ? [revised, 'failure', runUrl(f.runId)] : [revised, 'success', link(base)]
    ])
  }
})

test('a push still checks other heads after a GitHub error and reports the failed run', async () => {
  const f = fixture()
  const other = f.addPR('main', revised)
  const listComments = f.github.rest.issues.listComments
  f.github.rest.issues.listComments = args => {
    if (args.issue_number === f.pr.number) throw conflict(503)
    return listComments(args)
  }
  await assert.rejects(f.run({ref: 'refs/heads/main'}), /CLA revalidation failed/)
  assert.deepEqual(f.statusCalls.map(s => [s.sha, s.state]), [
    [head, 'pending'], [head, 'failure'], [revised, 'pending'], [revised, 'failure']
  ])
  assert.equal(f.statusCalls[1].target_url, runUrl(f.runId))
  assertSigningPrompt(other.comments[0].body)
})

// Temporary smoke PR comment to trigger CLA workflow status check.
