import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const workflow = readFileSync(new URL('../workflows/cla.yml', import.meta.url), 'utf8')
const script = workflow.split('script: |\n')[1].replace(/^ {12}/gm, '')
const AsyncFunction = (async () => {}).constructor
const execute = new AsyncFunction('github', 'context', 'process', 'core', script)
const phrase = 'I have read the CLA Document and I hereby sign the CLA'
const marker = '<!-- selkie-cla-bot -->'
const repo = {owner: 'selkie-ml', repo: 'selkie'}
const url = 'https://github.com/selkie-ml/selkie'
const branch = 'cla-signatures'
const path = 'signatures/cla-v1.json'
const now = '2026-12-30T23:59:59Z'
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
    pr, commits: [commit(alice)], comments: [], statuses: [], updates: 0, reads: 0,
    tip: base, runId: 123, statusCalls: [], warnings: [], baseReads: 0,
    records: null, writes: 0, attempts: 0, conflicts: 0, bootstrap: [], actors: [],
    files: new Map([[base, readFileSync(new URL('../../CLA.md', import.meta.url))]])
  }
  let nextId = 100
  let root
  const git = {
    getRef({ref}) {
      if (ref === 'heads/' + pr.base.ref) {
        f.baseReads++
        return response({object: {sha: f.tip}})
      }
      assert.equal(ref, 'heads/' + branch)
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
    createCommit({tree, parents}) {
      assert.equal(tree, 'tree')
      assert.deepEqual(parents, [])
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
      f.attempts++
      if (f.conflicts-- > 0) {
        if (f.concurrent) f.records.push(f.concurrent)
        throw conflict(f.conflictCode ?? 409)
      }
      const updated = decode(args.content)
      assert.deepEqual(updated.slice(0, -1), f.records)
      f.records = updated
      f.writes++
    },
    createCommitStatus(status) {
      assert.equal(status.owner, repo.owner)
      assert.equal(status.repo, repo.repo)
      assert.equal(status.context, 'CLA / Contributor License Agreement')
      assert.equal(status.sha, head)
      if (Number.isSafeInteger(f.runId) && f.runId > 0) {
        assert.ok([link(f.tip), runUrl(f.runId)].includes(status.target_url))
      } else {
        assert.equal(status.target_url, undefined)
      }
      f.statusCalls.push(status)
      f.statuses.push(status.state)
    }
  }
  const pulls = {
    get({pull_number}) {
      assert.equal(pull_number, pr.number)
      f.reads++
      return response(structuredClone(pr))
    },
    listCommits() { return f.commits }
  }
  const issues = {
    listComments() { return f.comments },
    createComment({issue_number, body}) {
      assert.equal(issue_number, pr.number)
      assert.ok(body.startsWith(marker))
      f.comments.push({id: nextId++, user: bot, body})
    },
    updateComment({comment_id, body}) {
      const existing = f.comments.find(c => c.id === comment_id)
      assert.equal(existing.user, bot)
      existing.body = body
      f.updates++
    }
  }
  const github = {
    rest: {git, issues, pulls, repos},
    paginate(method, params) {
      assert.equal(params.per_page, 100)
      assert.equal(params.pull_number ?? params.issue_number, pr.number)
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
                  sender = user, overrides = {}} = {}) => {
    const id = nextId++
    const payload = {
      repository: {html_url: url, default_branch: 'main'}, sender,
      action: action ?? (user ? 'created' : 'opened'),
      pull_request: user ? undefined : {number: pr.number},
      issue: {number: pr.number, pull_request: issue ? {} : undefined, state: 'open'},
      comment: user && {id, user, body, html_url: url + '/pull/' + pr.number + '#issuecomment-' + id,
                        created_at: now, updated_at: now, ...overrides}
    }
    const before = f.statuses.length
    await execute(github, {eventName: user ? 'issue_comment' : 'pull_request_target',
                           payload, repo, sha: eventSha, runId: f.runId},
                  {env: {GITHUB_RUN_ATTEMPT: String(attempt)}}, {warning: msg => f.warnings.push(msg)})
    return f.statuses.slice(before).at(-1)
  }
  f.sign = (user, options) => f.run({user, body: phrase, ...options})
  return f
}

function assertSigningPrompt(body) {
  const [disclosure, block] = body.split('\n\n').slice(-2)
  assert.equal(block, '```text\n' + phrase + '\n```')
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
    cla_blob_sha: blobId(f.files.get(base)), cla_commit_sha: base, signed_phrase: phrase,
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
  assert.equal(f.updates, 1)
  assert.equal(f.comments.length, 1)
  f.pr.number++
  f.comments = []
  f.pr.head.repo.fork = false
  assert.equal(await f.run(), 'success')
  assert.deepEqual(f.comments, [])
  f.pr.user = {...bob, login: 'alice'}
  assert.equal(await f.run(), 'failure')
})

test('a signature belongs only to the commenter, even on another person’s PR', async () => {
  const f = fixture()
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
  assert.equal(await f.run({user: bob, body: 'recheck'}), 'success')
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
  assert.equal(await f.sign(alice, {eventSha: base}), 'failure')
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
  const sign = () => f.sign(alice, {eventSha: base})
  f.comments[0].updated_at = '2026-12-29T00:00:00Z'
  assert.equal(await sign(), 'failure')
  assert.ok(f.comments[0].body.includes(link(revised)))
  f.comments[0].updated_at = now
  assert.equal(await sign(), 'failure')
  assert.equal(f.records, null)
  f.comments[0].updated_at = '2026-12-30T23:59:58Z'
  assert.equal(await sign(), 'success')
  assert.equal(f.records[0].cla_sha256, sha256(f.files.get(revised)))
  assert.equal(f.records[0].cla_commit_sha, revised)
})

test('only exact created PR comments trigger the signing flow', async () => {
  const f = fixture()
  for (const body of ['> ' + phrase, '    ' + phrase, phrase + '.', phrase + '\nmore',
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
  f.large = true
  f.concurrent = {...f.records[0], user_id: 4, login: 'other', comment_id: 10}
  f.conflicts = 1
  assert.equal(await f.sign(bob), 'success')
  assert.equal(f.attempts, 2)
  assert.deepEqual(f.records.map(r => r.user_id), [1, 4, 2])
  const g = fixture()
  g.race = f.concurrent
  assert.equal(await g.sign(alice), 'success')
  assert.deepEqual(g.records.map(r => r.user_id), [4, 1])
})

test('retry a 422 after ledger advancement but stop on unchanged protected branches', async () => {
  const f = fixture()
  await f.sign(alice)
  f.conflictCode = 422
  f.conflicts = 1
  f.concurrent = {...f.records[0], user_id: 4, login: 'other', comment_id: 10}
  assert.equal(await f.sign(bob), 'success')
  assert.deepEqual(f.records.map(r => r.user_id), [1, 4, 2])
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
  const valid = f.records[0]
  for (const [field, values] of Object.entries({
    cla_commit_sha: [undefined, [base], base.slice(1), base + '0', 'z'.repeat(40)],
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
