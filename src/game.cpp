#include "game.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace game {

const char* enemyStateName(EnemyState state) {
    switch (state) {
        case EnemyState::Idle: return "Idle";
        case EnemyState::Patrol: return "Patrol";
        case EnemyState::Chase: return "Chase";
        case EnemyState::Attack: return "Attack";
        case EnemyState::Dead: return "Dead";
    }
    return "Unknown";
}

AABB makeAABB(Vec2 pos, float scale) {
    const float half = 0.5f * scale;
    return {{pos.x - half, pos.y - half}, {pos.x + half, pos.y + half}};
}

bool overlaps(const AABB& a, const AABB& b) {
    return a.min.x < b.max.x && a.max.x > b.min.x &&
           a.min.y < b.max.y && a.max.y > b.min.y;
}

float distance(Vec2 a, Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

void keepInsideView(Entity& entity, const ViewBounds& bounds, bool rotating, bool bounce) {
    const float halfSprite = 0.5f * entity.baseScale * (rotating ? kSqrt2 : 1.0f);
    const float maxX = std::max(0.0f, bounds.halfWidth - halfSprite);
    const float maxY = std::max(0.0f, bounds.halfHeight - halfSprite);

    if (entity.pos.x < -maxX) {
        entity.pos.x = -maxX;
        if (bounce) entity.vel.x = std::fabs(entity.vel.x);
    } else if (entity.pos.x > maxX) {
        entity.pos.x = maxX;
        if (bounce) entity.vel.x = -std::fabs(entity.vel.x);
    }
    if (entity.pos.y < -maxY) {
        entity.pos.y = -maxY;
        if (bounce) entity.vel.y = std::fabs(entity.vel.y);
    } else if (entity.pos.y > maxY) {
        entity.pos.y = maxY;
        if (bounce) entity.vel.y = -std::fabs(entity.vel.y);
    }
}

namespace {

// Walk back to the patrol segment [left, right] at y = home.y, then move back and forth.
void updatePatrol(Entity& enemy, const ViewBounds& bounds, float dt) {
    const float halfSprite = 0.5f * enemy.baseScale * kSqrt2;
    const float maxX = std::max(0.0f, bounds.halfWidth - halfSprite);
    const float maxY = std::max(0.0f, bounds.halfHeight - halfSprite);

    // Home must stay valid even after the window shrinks.
    const float homeX = std::clamp(enemy.home.x, -maxX, maxX);
    const float homeY = std::clamp(enemy.home.y, -maxY, maxY);
    const float left = std::max(-maxX, homeX - enemy.patrolRange);
    const float right = std::min(maxX, homeX + enemy.patrolRange);

    // Returned from Chase/Attack: head back to the closest point on the patrol lane first.
    if (enemy.pos.x < left || enemy.pos.x > right ||
        std::fabs(enemy.pos.y - homeY) > 0.001f) {
        const float targetX = std::clamp(enemy.pos.x, left, right);
        const float dx = targetX - enemy.pos.x;
        const float dy = homeY - enemy.pos.y;
        const float len = std::sqrt(dx * dx + dy * dy);
        if (len > 0.0001f) {
            const float speed = enemy.patrolSpeed;
            const float step = std::min(speed * dt, len);
            enemy.vel = {dx / len * speed, dy / len * speed};
            enemy.pos.x += dx / len * step;
            enemy.pos.y += dy / len * step;
        } else {
            enemy.vel = {0.0f, 0.0f};
        }
        return;
    }

    // On the lane: move back and forth between left and right.
    if (enemy.patrolDir == 0.0f) {
        enemy.patrolDir = 1.0f;
    }
    if (enemy.pos.x <= left + 0.0001f) {
        enemy.patrolDir = 1.0f;
    } else if (enemy.pos.x >= right - 0.0001f) {
        enemy.patrolDir = -1.0f;
    }

    float nextX = enemy.pos.x + enemy.patrolDir * enemy.patrolSpeed * dt;
    if (nextX < left) {
        nextX = left;
        enemy.patrolDir = 1.0f;
    } else if (nextX > right) {
        nextX = right;
        enemy.patrolDir = -1.0f;
    }
    enemy.pos.x = nextX;
    enemy.pos.y = homeY;
    enemy.vel = {enemy.patrolDir * enemy.patrolSpeed, 0.0f};
}

void updateChase(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    const float dx = playerPos.x - enemy.pos.x;
    const float dy = playerPos.y - enemy.pos.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len > 0.0001f) {
        enemy.vel = {dx / len * enemy.chaseSpeed, dy / len * enemy.chaseSpeed};
        enemy.pos.x += enemy.vel.x * dt;
        enemy.pos.y += enemy.vel.y * dt;
    }
    keepInsideView(enemy, bounds, true, false);
}

// Movement / scale behaviour of the current state (no stateTime/rot increment here).
void runStateBehavior(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    switch (enemy.state) {
        case EnemyState::Idle:
            enemy.vel = {0.0f, 0.0f};
            enemy.scale = enemy.baseScale;
            break;
        case EnemyState::Patrol:
            updatePatrol(enemy, bounds, dt);
            enemy.scale = enemy.baseScale;
            break;
        case EnemyState::Chase:
            updateChase(enemy, playerPos, bounds, dt);
            enemy.scale = enemy.baseScale;
            break;
        case EnemyState::Attack:
            // Stop and pulse the scale so Attack is clearly visible without UI.
            enemy.vel = {0.0f, 0.0f};
            enemy.scale = enemy.baseScale * (1.0f + 0.10f * std::sin(enemy.stateTime * 18.0f));
            break;
        case EnemyState::Dead:
            // Hidden until updateEnemyRespawn() brings the enemy back.
            enemy.vel = {0.0f, 0.0f};
            enemy.scale = 0.0f;
            break;
    }
}

}  // namespace

EnemyState fsmNextState(const Entity& enemy, Vec2 playerPos) {
    const float dist = distance(enemy.pos, playerPos);

    // Transitions: distance first, then time spent in the current state.
    switch (enemy.state) {
        case EnemyState::Idle:
            if (dist <= enemy.attackRadius) return EnemyState::Attack;
            if (dist <= enemy.detectRadius) return EnemyState::Chase;
            if (enemy.stateTime >= enemy.idleDuration) return EnemyState::Patrol;
            return EnemyState::Idle;
        case EnemyState::Patrol:
            if (dist <= enemy.attackRadius) return EnemyState::Attack;
            if (dist <= enemy.detectRadius) return EnemyState::Chase;
            return EnemyState::Patrol;
        case EnemyState::Chase:
            if (dist <= enemy.attackRadius) return EnemyState::Attack;
            if (dist > enemy.detectRadius) return EnemyState::Patrol;
            return EnemyState::Chase;
        case EnemyState::Attack:
            if (dist > enemy.detectRadius) return EnemyState::Patrol;
            if (dist > enemy.attackRadius) return EnemyState::Chase;
            return EnemyState::Attack;
        case EnemyState::Dead:
            // Only updateEnemyRespawn() leaves Dead (after respawnTime).
            return EnemyState::Dead;
    }
    return enemy.state;
}

void setEnemyState(Entity& enemy, EnemyState next) {
    if (enemy.state == next) {
        return;
    }
    enemy.state = next;
    enemy.stateTime = 0.0f;
    if (next == EnemyState::Dead) {
        enemy.scale = 0.0f;  // hidden until respawn
    } else if (next != EnemyState::Attack) {
        enemy.scale = enemy.baseScale;  // stop the attack pulse when leaving Attack
    }
}

void updateEnemyBehavior(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    if (enemy.state == EnemyState::Dead) {
        return;  // Dead: updateEnemyRespawn() is the only place advancing stateTime
    }
    enemy.stateTime += dt;
    enemy.rot += enemy.rotSpeed * dt;
    runStateBehavior(enemy, playerPos, bounds, dt);
}

void updateEnemy(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    if (enemy.state == EnemyState::Dead) {
        return;  // Dead: updateEnemyRespawn() is the only place advancing stateTime
    }
    enemy.stateTime += dt;
    enemy.rot += enemy.rotSpeed * dt;
    setEnemyState(enemy, fsmNextState(enemy, playerPos));
    runStateBehavior(enemy, playerPos, bounds, dt);
}

const char* gameStateName(GameState state) {
    switch (state) {
        case GameState::Playing: return "Playing";
        case GameState::Won: return "Won";
        case GameState::Lost: return "Lost";
    }
    return "Unknown";
}

// Step 16: Bullet and combat functions

void updateBullets(Bullet bullets[], uint32_t count, const ViewBounds& bounds, float dt) {
    for (uint32_t i = 0; i < count; ++i) {
        Bullet& b = bullets[i];
        if (!b.active) continue;

        b.pos.x += b.vel.x * dt;
        b.pos.y += b.vel.y * dt;
        b.life -= dt;

        // Despawn if lifetime expired or out of bounds
        if (b.life <= 0.0f ||
            b.pos.x < -bounds.halfWidth || b.pos.x > bounds.halfWidth ||
            b.pos.y < -bounds.halfHeight || b.pos.y > bounds.halfHeight) {
            b.active = false;
        }
    }
}

bool tryFireBullet(Bullet bullets[], uint32_t count, const Entity& player, float cooldown, float speed, float life) {
    (void)cooldown;  // cooldown is enforced by the caller's fireCooldownTimer_ (main.cpp)
    // Find inactive bullet slot
    for (uint32_t i = 0; i < count; ++i) {
        if (!bullets[i].active) {
            bullets[i].pos = player.pos;
            bullets[i].vel = {player.lastInputDir.x * speed, player.lastInputDir.y * speed};
            bullets[i].life = life;
            bullets[i].active = true;
            std::ostringstream line;
            line << std::fixed << std::setprecision(2)
                 << "[Bullet] fired slot " << i << ": pos=(" << bullets[i].pos.x << ", "
                 << bullets[i].pos.y << ") vel=(" << bullets[i].vel.x << ", "
                 << bullets[i].vel.y << ") life=" << bullets[i].life << "s";
            std::cout << line.str() << "\n";
            return true;
        }
    }
    return false; // pool full
}

uint32_t processBulletCollisions(Bullet bullets[], uint32_t bulletCount, Entity enemies[], uint32_t enemyCount) {
    uint32_t despawned = 0;
    for (uint32_t i = 0; i < bulletCount; ++i) {
        Bullet& b = bullets[i];
        if (!b.active) continue;

        AABB bulletBox = makeAABB(b.pos, b.baseScale);
        for (uint32_t e = 0; e < enemyCount; ++e) {
            Entity& enemy = enemies[e];
            if (enemy.kind != EntityKind::Enemy || enemy.state == EnemyState::Dead) continue;

            AABB enemyBox = makeAABB(enemy.pos, enemy.baseScale);
            if (overlaps(bulletBox, enemyBox)) {
                // Hit!
                enemy.hp -= 1;
                b.active = false;
                despawned++;
                std::cout << "[Bullet] hit enemy[" << e << "] -> HP " << enemy.hp << "/"
                          << enemy.maxHp << "\n";
                break; // bullet can only hit one enemy
            }
        }
    }
    return despawned;
}

void processEnemyPlayerDamage(Entity& player, Entity enemies[], uint32_t enemyCount, float dt, float invulnTime) {
    (void)dt;  // hit timing is governed by player.invulnTimer, updated by updatePlayerInvuln()

    AABB playerBox = makeAABB(player.pos, player.baseScale);
    bool hitThisFrame = false;
    for (uint32_t e = 0; e < enemyCount; ++e) {
        Entity& enemy = enemies[e];
        if (enemy.kind != EntityKind::Enemy) {
            continue;
        }
        if (enemy.state != EnemyState::Attack) {
            // Idle/Patrol/Chase/Dead are not attacking: re-arm the contact latch.
            enemy.collidingWithPlayer = false;
            continue;
        }

        AABB enemyBox = makeAABB(enemy.pos, enemy.baseScale);
        const bool overlapping = overlaps(playerBox, enemyBox);
        // Edge-trigger: only a non-overlap -> overlap transition can hurt the
        // player. collidingWithPlayer latches the current contact, so standing
        // inside an Attack enemy does not damage again until contact is broken.
        const bool risingEdge = overlapping && !enemy.collidingWithPlayer;
        enemy.collidingWithPlayer = overlapping;
        if (!risingEdge || hitThisFrame || player.invulnTimer > 0.0f) {
            continue;
        }

        // Damage! (1 HP per contact edge, then invulnerable for invulnTime)
        player.hp = std::max(0, player.hp - 1);
        player.invulnTimer = invulnTime;  // configurable via --invuln-time
        hitThisFrame = true;
        std::ostringstream line;
        line << std::fixed << std::setprecision(2)
             << "[Combat] player hit by enemy[" << e << "] -> HP " << player.hp << "/"
             << player.maxHp << ", invuln=" << invulnTime << "s (overlap edge)";
        std::cout << line.str() << "\n";
    }
}

void updatePlayerInvuln(Entity& player, float dt) {
    if (player.invulnTimer > 0.0f) {
        player.invulnTimer = std::max(0.0f, player.invulnTimer - dt);
    }
}

void updateEnemyRespawn(Entity enemies[], uint32_t enemyCount, float dt, float respawnTime) {
    for (uint32_t e = 0; e < enemyCount; ++e) {
        Entity& enemy = enemies[e];
        if (enemy.kind != EntityKind::Enemy) continue;

        if (enemy.state == EnemyState::Dead) {
            // The ONLY place stateTime is advanced while Dead (updateGame and
            // updateEnemy*/updateEnemyBehavior skip Dead enemies).
            enemy.stateTime += dt;
            if (enemy.stateTime >= respawnTime) {
                // Respawn at home with full HP, back to Idle.
                enemy.hp = enemy.maxHp;
                enemy.pos = enemy.home;
                enemy.state = EnemyState::Idle;
                enemy.stateTime = 0.0f;
                enemy.scale = enemy.baseScale;
                enemy.vel = {0.0f, 0.0f};
                enemy.collidingWithPlayer = false;
                std::ostringstream line;
                line << std::fixed << std::setprecision(2)
                     << "[Enemy] enemy[" << e << "] respawned at home ("
                     << enemy.pos.x << ", " << enemy.pos.y << ") with HP " << enemy.hp
                     << "/" << enemy.maxHp;
                std::cout << line.str() << "\n";
            }
        } else if (enemy.hp <= 0 && enemy.state != EnemyState::Dead) {
            // Just died: hide the sprite and start the single respawn timer.
            enemy.state = EnemyState::Dead;
            enemy.stateTime = 0.0f;
            enemy.scale = 0.0f;  // CPU sprite hidden; write_tlas_instances.comp parks it far away
            enemy.vel = {0.0f, 0.0f};
            enemy.collidingWithPlayer = false;
            std::ostringstream line;
            line << std::fixed << std::setprecision(1)
                 << "[Enemy] enemy[" << e << "] dead -> respawn in " << respawnTime << "s";
            std::cout << line.str() << "\n";
        }
    }
}

void updatePlayerHP(Entity& player, float dt) {
    updatePlayerInvuln(player, dt);
}

GameState checkWinLose(const Entity& player, float surviveTime, float gameTime) {
    if (player.hp <= 0) return GameState::Lost;
    if (gameTime >= surviveTime) return GameState::Won;
    return GameState::Playing;
}

Entity makeBulletEntity(const Bullet& bullet) {
    // Sprite-side view of a bullet (bullets are rendered directly from the pool,
    // not through entities_, so this helper is unused by main.cpp).
    Entity e;
    e.kind = EntityKind::Object;
    e.pos = bullet.pos;
    e.vel = bullet.vel;
    e.baseScale = bullet.baseScale;  // AABB half-size used by processBulletCollisions
    e.scale = 0.12f;                 // visual scale used by bulletModelMatrix()
    return e;
}

}  // namespace game
