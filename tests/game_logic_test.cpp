// Regression tests for the pure C++ game logic (src/game.cpp, Step 16b).
// No Vulkan / GLFW / window needed: builds and runs standalone, e.g.
//   g++ -std=c++20 -Wall -Wextra -I src tests/game_logic_test.cpp src/game.cpp -o game_logic_test
// or with CMake: cmake -S . -B build-test -DBUILD_GAME_LOGIC_TEST=ON && cmake --build build-test --target game_logic_test
// Exit code 0 = all checks passed. See tests/README.md.
#include "game.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

using namespace game;

static int checksRun = 0;
static int failures = 0;

static void check(bool cond, const char* what) {
    ++checksRun;
    std::printf("[%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) ++failures;
}

// Runs fn() while std::cout is redirected into a string, so the log lines
// emitted by game.cpp (which are part of the contract) can be asserted.
template <typename F>
static std::string captureStdout(F&& fn) {
    std::ostringstream oss;
    std::streambuf* old = std::cout.rdbuf(oss.rdbuf());
    fn();
    std::cout.rdbuf(old);
    return oss.str();
}

static bool near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

int main() {
    const ViewBounds vb{1.78f, 1.0f};

    // ---- A. Bullet pool / fire / update -------------------------------------
    {
        Bullet b[kMaxBullets]{};
        Entity p;
        p.kind = EntityKind::Player;
        p.pos = {0.0f, 0.0f};
        p.lastInputDir = {1.0f, 0.0f};

        check(tryFireBullet(b, kMaxBullets, p, 0.25f, 4.0f, 2.0f), "fire: first shot succeeds");
        check(b[0].active && b[0].vel.x == 4.0f && b[0].vel.y == 0.0f && b[0].life == 2.0f,
              "fire: slot 0 has vel=(4,0), life=2, active");
        check(tryFireBullet(b, kMaxBullets, p, 0.25f, 4.0f, 2.0f),
              "fire: second call succeeds even with cooldown 0.25 (cooldown is gated by the caller)");

        // Fill the rest of the pool and overflow.
        uint32_t fired = 2;
        for (int i = 0; i < 100; ++i) {
            if (tryFireBullet(b, kMaxBullets, p, 0.25f, 4.0f, 2.0f)) ++fired;
        }
        check(fired == kMaxBullets, "pool: exactly 32 bullets max");

        // updateBullets() is called once per frame: one 0.1 s step moves
        // 4 * 0.1 = 0.4 units and decrements life by 0.1 (not double-integrated).
        Bullet one[kMaxBullets]{};
        one[0].active = true;
        one[0].pos = {0.0f, 0.0f};
        one[0].vel = {4.0f, 0.0f};
        one[0].life = 2.0f;
        updateBullets(one, kMaxBullets, vb, 0.1f);
        check(near(one[0].pos.x, 0.4f) && near(one[0].life, 1.9f) && one[0].active,
              "update: single call moves 0.4 units, life 2.0 -> 1.9, still active");

        // A full 2 s lifetime at 4 u/s travels 8 units (double update would
        // travel 16 units and expire after 1 s). Use large bounds so the
        // lifetime, not the view boundary, is what despawns the bullet.
        const ViewBounds big{100.0f, 100.0f};
        Bullet trav[1]{};
        trav[0].active = true;
        trav[0].pos = {0.0f, 0.0f};
        trav[0].vel = {4.0f, 0.0f};
        trav[0].life = 2.0f;
        for (int i = 0; i < 20; ++i) {
            updateBullets(trav, 1, big, 0.1f);
        }
        check(near(trav[0].pos.x, 8.0f) && !trav[0].active,
              "update: 2 s lifetime at 4 u/s reaches x=8 and despawns on life <= 0");

        // Bounds despawn.
        Bullet oob[kMaxBullets]{};
        oob[0].active = true;
        oob[0].pos = {1.7f, 0.0f};
        oob[0].vel = {4.0f, 0.0f};
        oob[0].life = 2.0f;
        updateBullets(oob, kMaxBullets, vb, 0.1f);
        check(!oob[0].active, "update: despawns out of bounds (x > halfWidth)");

        // Lifetime despawn.
        Bullet exp[kMaxBullets]{};
        exp[0].active = true;
        exp[0].pos = {0.0f, 0.0f};
        exp[0].vel = {0.0f, 0.0f};
        exp[0].life = 0.05f;
        updateBullets(exp, kMaxBullets, vb, 0.1f);
        check(!exp[0].active, "update: despawns when life <= 0");

        // Direction = last input dir (left).
        Bullet left[kMaxBullets]{};
        p.lastInputDir = {-1.0f, 0.0f};
        captureStdout([&] { tryFireBullet(left, kMaxBullets, p, 0.25f, 4.0f, 2.0f); });
        check(left[0].vel.x == -4.0f && left[0].vel.y == 0.0f, "fire: follows lastInputDir (-1,0)");
    }

    // ---- B. Bullet collisions ------------------------------------------------
    {
        Entity enemies[3]{};
        enemies[0].kind = EntityKind::Enemy;
        enemies[0].pos = {0.5f, 0.0f};
        enemies[0].baseScale = 0.38f;
        enemies[0].hp = 3;
        enemies[0].maxHp = 3;
        enemies[1].kind = EntityKind::Enemy;
        enemies[1].pos = {0.5f, 0.0f};
        enemies[1].baseScale = 0.38f;
        enemies[1].hp = 3;
        enemies[1].maxHp = 3;
        enemies[1].state = EnemyState::Dead;
        enemies[2].kind = EntityKind::Object;
        enemies[2].pos = {0.5f, 0.0f};
        enemies[2].baseScale = 0.38f;

        Bullet b[kMaxBullets]{};
        b[0].pos = {0.5f, 0.0f};
        b[0].life = 2.0f;
        b[0].active = true;
        b[0].baseScale = 0.15f;
        uint32_t d = 0;
        std::string hitOut = captureStdout([&] { d = processBulletCollisions(b, kMaxBullets, enemies, 3); });
        check(d == 1 && !b[0].active, "hit: bullet despawns on hit, despawned == 1");
        check(enemies[0].hp == 2, "hit: first live enemy loses 1 HP (3 -> 2)");
        check(enemies[1].hp == 3, "hit: Dead enemy is ignored");
        check(enemies[2].hp == 3, "hit: non-Enemy kind in the entity array is ignored");
        check(enemies[0].state != EnemyState::Dead,
              "hit: collision only lowers HP; Dead is entered by updateEnemyRespawn()");
        check(hitOut == "[Bullet] hit enemy[0] -> HP 2/3\n",
              "log: bullet hit line '[Bullet] hit enemy[0] -> HP 2/3'");

        // One bullet can only hit one enemy.
        Entity pair[2]{};
        pair[0].kind = EntityKind::Enemy;
        pair[0].pos = {0.5f, 0.0f};
        pair[0].baseScale = 0.4f;
        pair[0].hp = 3;
        pair[1] = pair[0];
        Bullet b2[kMaxBullets]{};
        b2[0].pos = {0.5f, 0.0f};
        b2[0].life = 2.0f;
        b2[0].active = true;
        b2[0].baseScale = 0.15f;
        captureStdout([&] { processBulletCollisions(b2, kMaxBullets, pair, 2); });
        check(pair[0].hp == 2 && pair[1].hp == 3, "hit: one bullet damages only one enemy");

        // Lethal hit: hp <= 0 stays non-Dead until updateEnemyRespawn runs.
        enemies[0].hp = 1;
        Bullet b3[kMaxBullets]{};
        b3[0].pos = {0.5f, 0.0f};
        b3[0].life = 2.0f;
        b3[0].active = true;
        b3[0].baseScale = 0.15f;
        captureStdout([&] { processBulletCollisions(b3, kMaxBullets, enemies, 3); });
        check(enemies[0].hp <= 0, "hit: lethal bullet brings HP to <= 0");
        check(enemies[0].state != EnemyState::Dead,
              "hit: enemy is not Dead until updateEnemyRespawn() handles it");
    }

    // ---- C. Dead entry + respawn timing (single timer owner) ----------------
    {
        Entity e[2]{};
        e[0].kind = EntityKind::Enemy;
        e[0].pos = {1.1f, 0.5f};
        e[0].home = {-1.15f, 0.5f};
        e[0].baseScale = 0.46f;
        e[0].scale = 0.46f;
        e[0].hp = 0;
        e[0].maxHp = 3;
        e[0].state = EnemyState::Patrol;
        e[0].stateTime = 1.0f;
        e[0].collidingWithPlayer = true;
        e[1].kind = EntityKind::Object;  // ignored even with hp <= 0
        e[1].hp = 0;
        e[1].scale = 0.77f;

        std::string deadOut = captureStdout([&] { updateEnemyRespawn(e, 2, 0.016f, 3.0f); });
        check(e[0].state == EnemyState::Dead, "respawn: hp <= 0 -> Dead on first update");
        check(e[0].scale == 0.0f, "respawn: Dead scale = 0 (sprite hidden)");
        check(e[0].stateTime == 0.0f, "respawn: Dead timer starts at 0");
        check(!e[0].collidingWithPlayer, "respawn: collidingWithPlayer reset on death");
        check(e[1].state == EnemyState::Idle && e[1].scale == 0.77f,
              "respawn: non-Enemy entity ignored");
        check(deadOut == "[Enemy] enemy[0] dead -> respawn in 3.0s\n",
              "log: single dead line with one decimal ('respawn in 3.0s')");

        std::string waitOut = captureStdout([&] {
            updateEnemyRespawn(e, 2, 1.0f, 3.0f);
            updateEnemyRespawn(e, 2, 1.0f, 3.0f);
        });
        check(waitOut.empty(), "log: no dead/respawn spam while waiting (1.0 s and 2.0 s)");
        check(e[0].state == EnemyState::Dead, "respawn: still Dead after 2.0 s of 3.0 s");

        std::string stillOut = captureStdout([&] { updateEnemyRespawn(e, 2, 0.99f, 3.0f); });
        check(stillOut.empty() && e[0].state == EnemyState::Dead,
              "respawn: still Dead at 2.99 s, no log");

        std::string respOut = captureStdout([&] { updateEnemyRespawn(e, 2, 0.02f, 3.0f); });
        check(e[0].state == EnemyState::Idle, "respawn: Idle after 3.01 s");
        check(e[0].hp == 3 && e[0].maxHp == 3, "respawn: HP restored to max (3/3)");
        check(e[0].pos.x == -1.15f && e[0].pos.y == 0.5f, "respawn: moved back to home");
        check(e[0].scale == 0.46f && e[0].stateTime == 0.0f && !e[0].collidingWithPlayer &&
                  e[0].vel.x == 0.0f && e[0].vel.y == 0.0f,
              "respawn: scale restored, stateTime 0, latch cleared, velocity 0");
        check(respOut == "[Enemy] enemy[0] respawned at home (-1.15, 0.50) with HP 3/3\n",
              "log: single respawn line with home position and HP");
        std::string afterOut = captureStdout([&] { updateEnemyRespawn(e, 2, 1.0f, 3.0f); });
        check(afterOut.empty(), "log: nothing while alive (no repeated death/respawn)");

        // respawnTime = 0: dies on one call, respawns on the next.
        Entity z[1]{};
        z[0].kind = EntityKind::Enemy;
        z[0].home = {0.3f, 0.4f};
        z[0].pos = {0.0f, 0.0f};
        z[0].baseScale = 0.3f;
        z[0].scale = 0.3f;
        z[0].hp = 0;
        z[0].maxHp = 3;
        z[0].state = EnemyState::Patrol;
        captureStdout([&] { updateEnemyRespawn(z, 1, 0.016f, 0.0f); });
        check(z[0].state == EnemyState::Dead, "respawn: --respawn-time 0 still enters Dead first");
        captureStdout([&] { updateEnemyRespawn(z, 1, 0.016f, 0.0f); });
        check(z[0].state == EnemyState::Idle && z[0].hp == 3 && z[0].pos.x == 0.3f &&
                  z[0].pos.y == 0.4f && z[0].scale == 0.3f,
              "respawn: --respawn-time 0 revives on next update at home with full HP");
    }

    // ---- D. Dead is a real FSM state; nothing else advances its timer --------
    {
        Entity e;
        e.kind = EntityKind::Enemy;
        e.pos = {1.0f, 0.5f};
        e.home = {1.0f, 0.5f};
        e.baseScale = 0.46f;
        e.scale = 0.0f;
        e.hp = 0;
        e.maxHp = 3;
        e.state = EnemyState::Dead;
        e.stateTime = 0.0f;
        e.rot = 0.25f;
        e.rotSpeed = 1.0f;
        e.vel = {1.0f, 0.0f};

        Entity f = e;
        captureStdout([&] { updateEnemy(f, {0.0f, 0.0f}, vb, 0.5f); });
        check(f.state == EnemyState::Dead && f.scale == 0.0f && f.stateTime == 0.0f &&
                  f.rot == 0.25f && f.vel.x == 1.0f,
              "dead+fsm: updateEnemy is a no-op (state, scale, stateTime, rot, vel)");

        Entity m = e;
        captureStdout([&] { updateEnemyBehavior(m, {0.0f, 0.0f}, vb, 0.5f); });
        check(m.state == EnemyState::Dead && m.scale == 0.0f && m.stateTime == 0.0f &&
                  m.rot == 0.25f,
              "dead+mlp: updateEnemyBehavior is a no-op");

        check(fsmNextState(e, {0.0f, 0.0f}) == EnemyState::Dead,
              "dead: fsmNextState(Dead) stays Dead regardless of player distance");

        // Simulate one frame of main: behaviour update + respawn update.
        Entity t[1] = {e};
        captureStdout([&] {
            updateEnemyBehavior(t[0], {0.0f, 0.0f}, vb, 0.5f);
            updateEnemyRespawn(t, 1, 0.5f, 3.0f);
        });
        check(t[0].state == EnemyState::Dead && near(t[0].stateTime, 0.5f),
              "dead: only updateEnemyRespawn advances stateTime (0.5 s in one 0.5 s frame, not 1.0 s)");

        Entity s = e;
        s.state = EnemyState::Patrol;
        s.scale = 0.46f;
        s.stateTime = 2.0f;
        setEnemyState(s, EnemyState::Dead);
        check(s.state == EnemyState::Dead && s.stateTime == 0.0f && s.scale == 0.0f,
              "setEnemyState(Dead): hides sprite (scale 0) and resets stateTime");

        Entity a = e;
        a.state = EnemyState::Attack;
        a.scale = 0.46f * 1.05f;
        a.stateTime = 1.0f;
        setEnemyState(a, EnemyState::Chase);
        check(a.state == EnemyState::Chase && a.stateTime == 0.0f && a.scale == 0.46f,
              "setEnemyState: leaving Attack restores baseScale and resets stateTime");

        // FSM sanity for living enemies (Idle -> Patrol once idleDuration passes).
        Entity idle;
        idle.kind = EntityKind::Enemy;
        idle.pos = {1.5f, 0.9f};
        idle.home = {1.5f, 0.9f};
        idle.baseScale = 0.4f;
        idle.scale = 0.4f;
        idle.idleDuration = 0.5f;
        idle.state = EnemyState::Idle;
        idle.stateTime = 1.0f;
        updateEnemy(idle, {0.0f, 0.0f}, vb, 0.1f);
        check(idle.state == EnemyState::Patrol, "fsm sanity: Idle past idleDuration -> Patrol (player far)");
    }

    // ---- E. State names -------------------------------------------------------
    {
        check(std::strcmp(enemyStateName(EnemyState::Idle), "Idle") == 0 &&
                  std::strcmp(enemyStateName(EnemyState::Patrol), "Patrol") == 0 &&
                  std::strcmp(enemyStateName(EnemyState::Chase), "Chase") == 0 &&
                  std::strcmp(enemyStateName(EnemyState::Attack), "Attack") == 0,
              "enemyStateName: Idle/Patrol/Chase/Attack");
        check(std::strcmp(enemyStateName(EnemyState::Dead), "Dead") == 0,
              "enemyStateName(Dead) == \"Dead\"");
        check(std::strcmp(gameStateName(GameState::Playing), "Playing") == 0 &&
                  std::strcmp(gameStateName(GameState::Won), "Won") == 0 &&
                  std::strcmp(gameStateName(GameState::Lost), "Lost") == 0,
              "gameStateName: Playing/Won/Lost");
    }

    // ---- F. Edge-triggered player damage + invulnerability --------------------
    {
        auto setup = [](Entity& player, Entity& enemy) {
            player = Entity{};
            player.kind = EntityKind::Player;
            player.pos = {0.0f, 0.0f};
            player.baseScale = 0.5f;   // AABB [-0.25, 0.25]
            player.hp = 3;
            player.maxHp = 3;
            player.invulnTimer = 0.0f;
            enemy = Entity{};
            enemy.kind = EntityKind::Enemy;
            enemy.pos = {0.3f, 0.0f};  // half 0.19 -> [0.11, 0.49]: overlaps player
            enemy.baseScale = 0.38f;
            enemy.state = EnemyState::Attack;
            enemy.hp = 3;
            enemy.maxHp = 3;
        };

        Entity player, enemy;
        setup(player, enemy);

        std::string hitOut = captureStdout(
            [&] { processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f); });
        check(player.hp == 2 && player.invulnTimer == 1.0f,
              "damage: fresh Attack overlap -> HP 3 -> 2, invuln = 1.0 s");
        check(enemy.collidingWithPlayer, "damage: contact latch set while overlapping");
        check(hitOut.find("[Combat] player hit by enemy[0] -> HP 2/3") != std::string::npos &&
                  hitOut.find("invuln=1.00s") != std::string::npos,
              "log: combat hit line with HP and invuln time");

        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 2, "damage: same-frame repeat while overlapping does not damage");

        updatePlayerInvuln(player, 0.5f);
        check(near(player.invulnTimer, 0.5f), "invuln: 0.5 s elapsed -> timer 0.5 s");
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 2, "damage: blocked while invulnTimer > 0");
        updatePlayerInvuln(player, 0.5f);
        check(near(player.invulnTimer, 0.0f), "invuln: timer reaches 0 after 1.0 s total");

        // The key edge-trigger regression: continuous overlap never damages twice,
        // even after the invulnerability window has expired.
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 2,
              "damage: still overlapping after invuln expires -> NO damage (needs a new overlap edge)");

        player.invulnTimer = 0.2f;
        updatePlayerInvuln(player, 0.5f);
        check(player.invulnTimer == 0.0f, "invuln: timer clamps to exactly 0 (never negative)");

        // Break contact: latch is re-armed without damage.
        enemy.pos = {0.9f, 0.0f};  // [0.71, 1.09]: separated
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 2 && !enemy.collidingWithPlayer,
              "damage: separated Attack enemy re-arms latch, no damage");

        // Re-enter contact: rising edge deals damage again.
        enemy.pos = {0.3f, 0.0f};
        std::string hit2Out = captureStdout(
            [&] { processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f); });
        check(player.hp == 1 && player.invulnTimer == 1.0f,
              "damage: re-entry rising edge damages again -> HP 2 -> 1");
        check(hit2Out.find("HP 1/3") != std::string::npos, "log: second combat line shows HP 1/3");

        // invulnTime = 0 + continuous overlap -> only the first edge hits.
        setup(player, enemy);
        captureStdout([&] {
            for (int i = 0; i < 3; ++i) {
                processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 0.0f);
            }
        });
        check(player.hp == 2, "damage: invulnTime=0, 3 calls continuous overlap -> only 1 hit (HP 2)");
        enemy.pos = {0.9f, 0.0f};
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 0.0f);
        check(player.hp == 2 && !enemy.collidingWithPlayer,
              "damage: invulnTime=0 break contact -> no damage, latch cleared");
        enemy.pos = {0.3f, 0.0f};
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 0.0f);
        check(player.hp == 1, "damage: invulnTime=0 re-entry damages again (HP 1)");

        // Non-Attack states never damage and clear the latch.
        setup(player, enemy);
        enemy.state = EnemyState::Chase;
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3 && !enemy.collidingWithPlayer,
              "damage: Chase enemy overlapping does NOT damage");
        enemy.state = EnemyState::Dead;
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3 && !enemy.collidingWithPlayer,
              "damage: Dead enemy overlapping does NOT damage");

        // Non-overlapping Attack enemy.
        setup(player, enemy);
        enemy.pos = {0.9f, 0.0f};
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3 && !enemy.collidingWithPlayer,
              "damage: separated Attack enemy does NOT damage");

        // Strict overlap: touching edges do not count.
        setup(player, enemy);
        enemy.pos = {0.44f, 0.0f};  // min.x = 0.25 == player max.x
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3 && !enemy.collidingWithPlayer,
              "damage: edge-touching AABBs do NOT count (strict overlap)");

        // Non-enemy kind ignored even if its state field says Attack.
        setup(player, enemy);
        enemy.kind = EntityKind::Object;
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3, "damage: non-Enemy kind ignored");

        // At most one hit per frame, even with two fresh Attack enemies and invulnTime 0.
        Entity two[2];
        setup(player, two[0]);
        two[1] = two[0];
        std::string multiOut = captureStdout(
            [&] { processEnemyPlayerDamage(player, two, 2, 0.016f, 0.0f); });
        check(player.hp == 2, "damage: two fresh Attack enemies in one frame -> only 1 HP lost");
        check(two[0].collidingWithPlayer && two[1].collidingWithPlayer,
              "damage: both overlapping contacts latched (no delayed second hit next frame)");
        processEnemyPlayerDamage(player, two, 2, 0.016f, 0.0f);
        check(player.hp == 2, "damage: next frame inside both enemies -> still HP 2");
        check(multiOut.find("[Combat] player hit by enemy[0]") != std::string::npos &&
                  multiOut.find("enemy[1]") == std::string::npos,
              "log: only the enemy that landed the hit is logged");

        // Invulnerability blocks a fresh edge; the consumed latch prevents a
        // delayed hit until contact is broken and re-established.
        setup(player, enemy);
        player.invulnTimer = 0.5f;
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3 && enemy.collidingWithPlayer && player.invulnTimer == 0.5f,
              "damage: invuln blocks a fresh edge without extending the timer");
        updatePlayerInvuln(player, 0.5f);
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 3, "damage: consumed edge does not hit after invuln expires");
        enemy.pos = {0.9f, 0.0f};
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        enemy.pos = {0.3f, 0.0f};
        processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f);
        check(player.hp == 2, "damage: break + re-enter after invuln expires damages (HP 2)");

        // HP clamps at 0.
        setup(player, enemy);
        player.hp = 1;
        captureStdout([&] { processEnemyPlayerDamage(player, &enemy, 1, 0.016f, 1.0f); });
        check(player.hp == 0, "damage: HP clamps at 0, never negative");
    }

    // ---- G. Win/lose ----------------------------------------------------------
    {
        Entity p;
        p.hp = 3;
        check(checkWinLose(p, 5.0f, 4.99f) == GameState::Playing, "winlose: 4.99 < 5.0 -> Playing");
        check(checkWinLose(p, 5.0f, 5.0f) == GameState::Won, "winlose: 5.0 >= 5.0 -> Won");
        p.hp = 0;
        check(checkWinLose(p, 5.0f, 5.0f) == GameState::Lost,
              "winlose: hp 0 -> Lost even when time reached (Lose has priority)");
        p.hp = -1;
        check(checkWinLose(p, 5.0f, 1.0f) == GameState::Lost, "winlose: hp negative -> Lost");
        p.hp = 1;
        check(checkWinLose(p, 5.0f, 100.0f) == GameState::Won,
              "winlose: hp > 0 and time >= survive -> Won");
    }

    // ---- H. makeBulletEntity copies the bullet fields -------------------------
    {
        Bullet b{};
        b.pos = {0.75f, 0.25f};
        b.vel = {4.0f, -1.0f};
        b.life = 2.0f;
        b.active = true;
        b.baseScale = 0.18f;
        Entity be = makeBulletEntity(b);
        check(be.pos.x == 0.75f && be.pos.y == 0.25f, "makeBulletEntity copies pos");
        check(be.vel.x == 4.0f && be.vel.y == -1.0f, "makeBulletEntity copies vel");
        check(be.baseScale == 0.18f && be.kind == EntityKind::Object && be.scale == 0.12f,
              "makeBulletEntity copies baseScale, kind=Object, visual scale=0.12");
    }

    // ---- I. Log formats (contract checked by the live tests) ------------------
    {
        Bullet pool[kMaxBullets]{};
        Entity p;
        p.kind = EntityKind::Player;
        p.pos = {0.0f, 0.0f};
        p.lastInputDir = {1.0f, 0.0f};
        std::string fireOut = captureStdout(
            [&] { tryFireBullet(pool, kMaxBullets, p, 0.25f, 4.0f, 2.0f); });
        check(fireOut == "[Bullet] fired slot 0: pos=(0.00, 0.00) vel=(4.00, 0.00) life=2.00s\n",
              "log: bullet fired line exact");
    }

    std::printf("\n==== %d/%d checks passed, %d FAILED ====\n", checksRun - failures,
                checksRun, failures);
    return failures == 0 ? 0 : 1;
}
