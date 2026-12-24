// Pure C++ game types, AABB collision and enemy FSM.
// No Vulkan / GLFW includes here: this file can be unit-tested or reused as-is.
#pragma once

#include <cstdint>

namespace game {

struct Vec2 {
    float x;
    float y;
};

// Axis-aligned bounding box on the z = 0 gameplay plane.
struct AABB {
    Vec2 min;
    Vec2 max;
};

enum class EntityKind {
    Player,
    Enemy,
    Object,
};

enum class EnemyState {
    Idle,
    Patrol,
    Chase,
    Attack,
    Dead,   // Step 16: enemy is dead, waiting for respawn
};

const char* enemyStateName(EnemyState state);

// Step 16: Game state for win/lose conditions
enum class GameState {
    Playing,
    Won,
    Lost,
};

const char* gameStateName(GameState state);

struct Bullet {
    Vec2 pos{0.0f, 0.0f};
    Vec2 vel{0.0f, 0.0f};
    float life = 0.0f;      // remaining lifetime
    bool active = false;    // true if this bullet slot is in use
    float baseScale = 0.15f; // AABB half-size for collision
};

// Visible half-size of the gameplay plane, supplied by the camera/window layer.
struct ViewBounds {
    float halfWidth;
    float halfHeight;
};

// A sprite in the game world. entities_[0] is the player; enemies also use the FSM fields.
struct Entity {
    EntityKind kind = EntityKind::Enemy;
    Vec2 pos{0.0f, 0.0f};       // world position on the z = 0 plane
    Vec2 vel{0.0f, 0.0f};       // current velocity in world units/s
    float rot = 0.0f;           // rotation around Z (radians)
    float rotSpeed = 0.0f;      // radians per second
    float baseScale = 1.0f;     // quad edge length in world units (used for AABB)
    float scale = 1.0f;         // current visual scale (pulses while in Attack)

    // Enemy FSM state
    EnemyState state = EnemyState::Idle;
    float stateTime = 0.0f;     // seconds spent in the current state

    // Enemy FSM tuning (per enemy)
    Vec2 home{0.0f, 0.0f};      // centre of the patrol area
    float patrolRange = 0.30f;  // patrol between home.x - range and home.x + range
    float patrolDir = 1.0f;     // +1 moving right, -1 moving left
    float patrolSpeed = 0.24f;
    float chaseSpeed = 0.60f;
    float detectRadius = 1.00f; // player closer than this -> Chase
    float attackRadius = 0.55f; // player closer than this -> Attack
    float idleDuration = 1.0f;  // Idle -> Patrol after this many seconds

    bool collidingWithPlayer = false;  // edge-trigger for "Hit" logging

    // Step 16: HP and combat
    int hp = 3;                 // current HP (default 3 for both player and enemies)
    int maxHp = 3;              // maximum HP
    float invulnTimer = 0.0f;   // invulnerability timer (player: damage flash, enemies: not used)
    Vec2 lastInputDir{1.0f, 0.0f}; // last non-zero input direction (for bullet firing)
};

inline constexpr float kSqrt2 = 1.41421356237f;

// AABB from position + scale (rotation is ignored in this step).
AABB makeAABB(Vec2 pos, float scale);

// True when two AABBs overlap (strict, touching edges do not count).
bool overlaps(const AABB& a, const AABB& b);

float distance(Vec2 a, Vec2 b);

// Keeps a whole sprite inside the visible area. Rotating sprites use the
// half-diagonal (bounding circle). When `bounce` is true, velocity flips at walls.
void keepInsideView(Entity& entity, const ViewBounds& bounds, bool rotating, bool bounce);

// Pure FSM transition table: returns the state the enemy should be in now
// (distance checks first, then stateTime for Idle). Does not modify the enemy.
EnemyState fsmNextState(const Entity& enemy, Vec2 playerPos);

// Applies a state chosen by an external policy (the GPU MLP) or by the FSM.
// Resets stateTime on a real change and stops the Attack scale pulse when leaving Attack.
void setEnemyState(Entity& enemy, EnemyState next);

// Advances stateTime/rotation and runs the movement/scale behaviour of enemy.state
// WITHOUT doing FSM transitions. Used when the MLP owns the state decisions.
// No-op while state == Dead: updateEnemyRespawn() is the only Dead timer owner.
void updateEnemyBehavior(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt);

// Full FSM update (fsmNextState + setEnemyState + behaviour). Kept as the pure-C++
// fallback path (--fsm) and as the reference policy for MLP comparisons.
// No-op while state == Dead.
void updateEnemy(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt);

// Step 16: Bullet and combat functions
constexpr uint32_t kMaxBullets = 32;  // fixed bullet pool

// Updates all active bullets once per frame: moves by vel*dt, decrements life,
// despawns when life <= 0 or outside ViewBounds. Call exactly once per frame.
void updateBullets(Bullet bullets[], uint32_t count, const ViewBounds& bounds, float dt);

// Fires a bullet from the player if cooldown allows
bool tryFireBullet(Bullet bullets[], uint32_t count, const Entity& player, float cooldown, float speed, float life);

// Handles bullet-enemy collisions: bullet hits enemy -> enemy HP--, bullet despawns
// Returns number of bullets despawned this frame
uint32_t processBulletCollisions(Bullet bullets[], uint32_t bulletCount, Entity enemies[], uint32_t enemyCount);

// Handles enemy-player collision damage. Only an Attack-state enemy that is
// overlapping the player AND was not overlapping on the previous sample
// (collidingWithPlayer rising edge) can deal 1 HP; player.invulnTimer > 0 blocks
// the hit. On a hit, invulnTimer is set to invulnTime. At most 1 hit per frame.
// (dt is unused; kept in the signature for call-site symmetry.)
void processEnemyPlayerDamage(Entity& player, Entity enemies[], uint32_t enemyCount, float dt, float invulnTime);

// Decrements player.invulnTimer by dt, clamped at 0. The renderer blinks the
// player sprite at 8 Hz while invulnTimer > 0.
void updatePlayerInvuln(Entity& player, float dt);

// Updates enemy dead/respawn logic. hp <= 0 enters Dead (scale=0, sprite hidden);
// this is the SOLE place that advances stateTime for Dead enemies, and the only
// place that leaves Dead (back to Idle at home with full HP after respawnTime).
void updateEnemyRespawn(Entity enemies[], uint32_t enemyCount, float dt, float respawnTime);

// Updates player HP and handles invulnerability
void updatePlayerHP(Entity& player, float dt);

// Checks win/lose conditions
GameState checkWinLose(const Entity& player, float surviveTime, float gameTime);

// Helper to make a bullet entity for rendering
Entity makeBulletEntity(const Bullet& bullet);

}  // namespace game
